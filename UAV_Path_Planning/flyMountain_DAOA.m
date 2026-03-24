%% flyMountain_DAOA.m
% Multi-path Multi-UAV planning, path conflict detection, dynamic obstacle avoidance (integrated DAOA)
% clear; clc; close all;

% Set default figure and axes background to white
set(0, 'DefaultFigureColor', [1 1 1]);
set(0, 'DefaultAxesColor', [1 1 1]);

% --- Increase default font sizes for all plots and texts ---
set(0, 'DefaultAxesFontSize', 14, 'DefaultTextFontSize', 14);
set(0, 'DefaultLegendFontSize', 14);

%% 1. Environment parameters - Load threat zones from CSV (optimized clustering)
fprintf('Loading threat data from CSV...\n');
data = readtable('data/dynamic_obstacle_dataset_full (1).csv');

% Extract detected obstacle points
obstacleData = data(data.obstacle_detected == 1, :);
fprintf('Detected %d obstacle points\n', height(obstacleData));

% Coordinate conversion parameters
R = 6371000; % Earth radius (meters)
deg2rad = pi/180;
lat0 = mean(obstacleData.latitude);
lon0 = mean(obstacleData.longitude);

% Convert to Cartesian coordinates (East, North, Alt)
x = (obstacleData.longitude - lon0) .* (R * cos(lat0*deg2rad) * deg2rad);
y = (obstacleData.latitude  - lat0) .* (R * deg2rad);
z = obstacleData.altitude * 0.01;  % altitude scaling
points = [x, y, z];

% Data normalization
meanVals = mean(points);
stdVals = std(points);
points = (points - meanVals) ./ stdVals;

% --- Optimized DBSCAN clustering parameters ---
eps = 0.35;      % neighborhood radius for clustering
minPts = 3;      % minimum core points

fprintf('Using DBSCAN clustering: eps=%.2f, minPts=%d\n', eps, minPts);
labels = dbscan(points, eps, minPts);

% Process clustering results
uniqueLabels = unique(labels);
uniqueLabels(uniqueLabels == -1) = []; % remove noise label
threat = [];
r = [];
threat_ids = {}; % store threat zone IDs

fprintf('Clustering result: %d threat zones\n', length(uniqueLabels));

for i = 1:length(uniqueLabels)
    clusterIdx = (labels == uniqueLabels(i));
    clusterPoints = points(clusterIdx, :);
    
    % Restore original scale
    rawPoints = clusterPoints .* stdVals + meanVals;
    
    % Compute cluster center (consider XY plane only)
    center = mean(rawPoints(:,1:2), 1);
    
    % Compute cluster radius: max distance + safety margin
    dists = sqrt(sum((rawPoints(:,1:2) - center).^2, 2));
    radius = max(dists) + 15;  % 15 m safety buffer
    
    threat = [threat; center];
    r = [r; radius];
    threat_ids{end+1} = sprintf('T%d', i); % assign threat ID
    
    fprintf('Threat %s: center(%.1f, %.1f), radius %.1f m, contains %d points\n', ...
            threat_ids{end}, center(1), center(2), radius, sum(clusterIdx));
end

% Add noise points as small threat zones
noiseIdx = (labels == -1);
if any(noiseIdx)
    noisePts = points(noiseIdx, :);
    rawNoise = noisePts .* stdVals + meanVals;
    for i = 1:size(rawNoise,1)
        threat = [threat; rawNoise(i,1:2)];
        r = [r; 10];  % fixed small radius (m)
        threat_ids{end+1} = sprintf('N%d', i); % noise threat ID
        fprintf('Added small noise threat point: center(%.1f, %.1f), radius 10 m\n', ...
                rawNoise(i,1), rawNoise(i,2));
    end
end

% Threat zone merging logic
fprintf('Merging contained smaller threat zones...\n');
% Sort by radius descending
[r_sorted, sortIdx] = sort(r, 'descend');
threat = threat(sortIdx, :);
r = r(sortIdx);
threat_ids = threat_ids(sortIdx);

% Mark threats to remove if fully contained within a larger threat
toRemove = false(size(r));
for i = 1:length(r)
    if toRemove(i), continue; end % skip already marked
    for j = i+1:length(r)
        if toRemove(j), continue; end
        % center distance
        distCenters = norm(threat(i,:) - threat(j,:));
        % if larger threat fully contains smaller one
        if distCenters + r(j) <= r(i)
            fprintf('Threat %s (r=%.1f) fully contains threat %s (r=%.1f), removing %s\n', ...
                    threat_ids{i}, r(i), threat_ids{j}, r(j), threat_ids{j});
            toRemove(j) = true;
        end
    end
end

% Delete marked threats
threat(toRemove, :) = [];
r(toRemove) = [];
threat_ids(toRemove) = [];
fprintf('Number of threat zones after merge: %d\n', size(threat,1));

% Ensure a reasonable number of threat zones (5-8)
minThreats = 5;
maxThreats = 8;
if size(threat,1) < minThreats
    fprintf('Not enough threat zones (<%d), adding extra random threats...\n', minThreats);
    numToAdd = minThreats - size(threat,1);
    for i = 1:numToAdd
        % Randomly generate threats within data range
        xRange = [min(x), max(x)];
        yRange = [min(y), max(y)];
        
        randX = xRange(1) + (xRange(2)-xRange(1)) * rand();
        randY = yRange(1) + (yRange(2)-yRange(1)) * rand();
        randR = 25 + 20 * rand(); % radius 25-45 m
        
        threat = [threat; randX, randY];
        r = [r; randR];
        threat_ids{end+1} = sprintf('R%d', i); % random threat ID
        fprintf('Added random threat %s: center(%.1f, %.1f), radius %.1f m\n', ...
                threat_ids{end}, randX, randY, randR);
    end
elseif size(threat,1) > maxThreats
    fprintf('Too many threat zones (%d), randomly selecting %d...\n', size(threat,1), maxThreats);
    randIdx = randperm(size(threat,1), maxThreats);
    threat = threat(randIdx, :);
    r = r(randIdx);
    threat_ids = threat_ids(randIdx);
end

%% 2. Dynamic threat zone parameters
fprintf('Initializing dynamic threat zone parameters...\n');
numThreats = size(threat, 1);
threat_speeds = 0.5 + 1.5 * rand(numThreats, 1); % speeds (0.5-2.0 m/s)
threat_directions = 2 * pi * rand(numThreats, 1); % random headings (0-2��)

% Movement boundaries for threats
boundary_margin = 50; % margin
x_min = min(x) - boundary_margin;
x_max = max(x) + boundary_margin;
y_min = min(y) - boundary_margin;
y_max = max(y) + boundary_margin;

% Threat types (0 - static, 1 - dynamic)
threat_types = ones(numThreats, 1); % default all dynamic
% Set ~30% to static
static_threats = randperm(numThreats, max(1, round(0.3*numThreats)));
threat_types(static_threats) = 0;

fprintf('Dynamic threat configuration:\n');
fprintf('ID\tType\tSpeed(m/s)\tDirection(rad)\tRadius(m)\n');
for i = 1:numThreats
    type_str = 'Dynamic';
    if threat_types(i) == 0
        type_str = 'Static';
    end
    fprintf('%s\t%s\t%.2f\t\t%.2f\t\t%.1f\n', ...
            threat_ids{i}, type_str, threat_speeds(i), threat_directions(i), r(i));
end

%% 3. Preset multiple path start/end points and UAV counts
% Expand start/end ranges by threat extents
xAll = [x; threat(:,1)];
yAll = [y; threat(:,2)];
xRange = [min(xAll), max(xAll)];
yRange = [min(yAll), max(yAll)];

% Three paths: start and end (x,y,z)
pathsStart = [
    xRange(1) + 0.1*(xRange(2)-xRange(1)), yRange(1) + 0.1*(yRange(2)-yRange(1)), 0;
    xRange(1) + 0.3*(xRange(2)-xRange(1)), yRange(1) + 0.7*(yRange(2)-yRange(1)), 0;
    xRange(1) + 0.8*(xRange(2)-xRange(1)), yRange(1) + 0.2*(yRange(2)-yRange(1)), 0
];

pathsEnd = [
    xRange(1) + 0.9*(xRange(2)-xRange(1)), yRange(1) + 0.9*(yRange(2)-yRange(1)), 100;
    xRange(1) + 0.7*(xRange(2)-xRange(1)), yRange(1) + 0.3*(yRange(2)-yRange(1)), 80;
    xRange(1) + 0.2*(xRange(2)-xRange(1)), yRange(1) + 0.8*(yRange(2)-yRange(1)), 90
];

% Ensure start/end safety
fprintf('Checking safety of start and end points...\n');
for pIdx = 1:size(pathsStart,1)
    % Check start
    startSafe = false;
    while ~startSafe
        startSafe = true;
        for k = 1:size(threat,1)
            dist = norm(pathsStart(pIdx,1:2) - threat(k,:));
            if dist < r(k) + 15 % safety buffer
                fprintf('Path %d start is inside threat %s (distance=%.2f < safe radius %.2f), regenerating...\n', ...
                        pIdx, threat_ids{k}, dist, r(k)+15);
                startSafe = false;
                % regenerate start
                pathsStart(pIdx,1:2) = [xRange(1) + rand()*(xRange(2)-xRange(1)), ...
                                       yRange(1) + rand()*(yRange(2)-yRange(1))];
                break;
            end
        end
    end
    
    % Check end
    endSafe = false;
    while ~endSafe
        endSafe = true;
        for k = 1:size(threat,1)
            dist = norm(pathsEnd(pIdx,1:2) - threat(k,:));
            if dist < r(k) + 15 % safety buffer
                fprintf('Path %d end is inside threat %s (distance=%.2f < safe radius %.2f), regenerating...\n', ...
                        pIdx, threat_ids{k}, dist, r(k)+15);
                endSafe = false;
                % regenerate end
                pathsEnd(pIdx,1:2) = [xRange(1) + rand()*(xRange(2)-xRange(1)), ...
                                     yRange(1) + rand()*(yRange(2)-yRange(1))];
                break;
            end
        end
    end
end
fprintf('All start and end points are safe!\n');

uavCountPerPath = [3, 2, 1]; % number of UAVs per path
numPaths = size(pathsStart,1);
totalUAVs = sum(uavCountPerPath);

%% 4. Generate each path (supports dynamic threats) and enforce threat avoidance
allRoutePts = cell(numPaths,1);
allSmoothPaths = cell(numPaths,1);
pathLengths = zeros(numPaths,1); % store path lengths
safetyMargin = 5; % m, minimum margin outside threat radius

fprintf('Generating initial paths...\n');
for pIdx = 1:numPaths
    % Generate tangent points for obstacle avoidance - limit number of points
    tangentPts = generateTangentPoints(threat, r);
    
    % Limit maximum nodes to avoid explosion
    maxNodes = 50;
    if size(tangentPts, 1) > maxNodes
        fprintf('Warning: path %d has %d tangent points, sampling %d randomly\n', pIdx, size(tangentPts,1), maxNodes);
        randIdx = randperm(size(tangentPts,1), maxNodes);
        tangentPts = tangentPts(randIdx, :);
    end
    
    nodes = [pathsStart(pIdx,:); tangentPts; pathsEnd(pIdx,:)];
    N = size(nodes,1);
    
    % Build graph: connect node pairs that do not intersect threats
    G = inf(N);
    for i = 1:N-1
        for j = i+1:N
            if ~segmentIntersects(nodes(i,:), nodes(j,:), threat, r)
                G(i,j) = norm(nodes(i,:)-nodes(j,:));
            end
        end
    end

    % Dijkstra shortest path
    [dist, prev] = dijkstra_shortest(G,1,N);
    
    % Reconstruct path
    if isinf(dist)
        fprintf('Warning: path %d has no feasible path, using straight connection\n', pIdx);
        routePts = [pathsStart(pIdx,:); pathsEnd(pIdx,:)];
    else
        route = [N];
        current = N;
        maxSteps = N*2;
        stepCount = 0;
        pathValid = true;
        
        while current ~= 1 && stepCount < maxSteps
            stepCount = stepCount + 1;
            prevNode = prev(current);
            
            % Validate predecessor
            if prevNode < 1 || prevNode > N || prevNode == 0
                fprintf('Invalid predecessor node %d -> %d, using straight connection\n', current, prevNode);
                pathValid = false;
                break;
            end
            
            route = [prevNode, route];
            current = prevNode;
        end
        
        if ~pathValid || stepCount >= maxSteps
            fprintf('Path reconstruction failed, using straight connection\n');
            routePts = [pathsStart(pIdx,:); pathsEnd(pIdx,:)];
        else
            routePts = nodes(route,:);
        end
    end
    
    allRoutePts{pIdx} = routePts;

    % B-spline smoothing (may cross threats; enforce correction later)
    M = size(routePts,1);
    if M < 2
        smoothPath = routePts;
    else
        t = 1:M;
        tq = linspace(1,M,100);
        xs = spline(t, routePts(:,1).', tq);
        ys = spline(t, routePts(:,2).', tq);
        zs = spline(t, routePts(:,3).', tq);
        smoothPath = [xs.', ys.', zs.'];
    end
    
    % Enforce threat avoidance (XY plane) and do light smoothing
    smoothPath = enforceThreatAvoidanceOnPath(smoothPath, threat, r, safetyMargin);
    
    allSmoothPaths{pIdx} = smoothPath;
    
    % Compute path length
    pathLengths(pIdx) = calculatePathLength(smoothPath);
    fprintf('Path %d initial length (after correction): %.2f m\n', pIdx, pathLengths(pIdx));
end

%% 5. Assign each UAV a path
allUAVPaths = cell(totalUAVs,1);
uavIdxGlobal = 0;
for pIdx = 1:numPaths
    nUAVs = uavCountPerPath(pIdx);
    for i = 1:nUAVs
        uavIdxGlobal = uavIdxGlobal + 1;
        allUAVPaths{uavIdxGlobal} = allSmoothPaths{pIdx};
    end
end

%% 6. Path conflict detection
safeDist = 15;
% Use each path's own frame count, but for scheduling use common min frames (see evaluateSchedule)
numFrames = size(allUAVPaths{1},1);
conflictMat = false(totalUAVs);
conflictFrameMat = cell(totalUAVs);

fprintf('Checking path conflicts...\n');
for i = 1:totalUAVs-1
    for j = i+1:totalUAVs
        % If path lengths differ, use minimum common frames
        nf_i = size(allUAVPaths{i},1);
        nf_j = size(allUAVPaths{j},1);
        nf = min(nf_i, nf_j);
        distVec = vecnorm(allUAVPaths{i}(1:nf,:) - allUAVPaths{j}(1:nf,:), 2, 2);
        conflictFrames = find(distVec < safeDist);
        if ~isempty(conflictFrames)
            conflictMat(i,j) = true;
            conflictMat(j,i) = true;
            conflictFrameMat{i,j} = conflictFrames;
            conflictFrameMat{j,i} = conflictFrames;
            fprintf('UAV%d and UAV%d have conflicts at %d frames\n', i, j, length(conflictFrames));
        end
    end
end

%% 7. Takeoff scheduling optimization using DAOA strategy (STRICT 30 RUNS)
fprintf('Optimizing takeoff schedule (DAOA) - Running 30 Independent Trials...\n');

% Optimization parameters (Enhanced for robustness)
popSize = 30;       % population size
maxIter = 600;      % max iterations
lb = 0;             % min delay
ub = 200;           % max delay
dim = totalUAVs;    % optimization dimension

% Objective: minimize max completion time + conflict penalties
fitnessFunc = @(delays) evaluateSchedule(delays, allUAVPaths, conflictFrameMat, numFrames, safeDist);

% Strict 30-run Experiment
num_runs = 30;
Results_UAV = struct();
Results_UAV.Best_Scores = zeros(num_runs, 1);
Results_UAV.Convergence_Curves = zeros(num_runs, maxIter);
Results_UAV.All_Best_Delays = zeros(num_runs, dim);

global_best_fitness = inf;
bestDelays = zeros(1, dim);
convCurve = zeros(1, maxIter); % Store best run for compatibility

% Use regular for loop to avoid parfor overhead/variable slicing issues
for run = 1:num_runs
    fprintf('Run %d/%d... ', run, num_runs);
    
    [run_bestDelays, run_bestFitness, run_convCurve] = DAOA(popSize, maxIter, lb, ub, dim, fitnessFunc);
    
    Results_UAV.Best_Scores(run) = run_bestFitness;
    Results_UAV.Convergence_Curves(run, :) = run_convCurve;
    Results_UAV.All_Best_Delays(run, :) = run_bestDelays;
    
    if run_bestFitness < global_best_fitness
        global_best_fitness = run_bestFitness;
        bestDelays = run_bestDelays;
        convCurve = run_convCurve;
    end
    fprintf('Fitness: %.4f\n', run_bestFitness);
end

% Save Results for strict analysis
save('results_UAV_strict.mat', 'Results_UAV');

fprintf('Optimization complete! Best fitness (overall): %.2f\n', global_best_fitness);
uavDelays = round(bestDelays); % integer-frame delays

% Plot Stability Boxplot
figure(101); clf;
boxplot(Results_UAV.Best_Scores, 'Labels', {'DAOA'});
title('UAV Scheduling Stability (30 Runs)');
ylabel('Fitness (Cost)');
grid on;
saveas(gcf, 'uav_stability_boxplot.png');

%% 8. Visualization
figure(1); clf;
set(gcf, 'Units', 'normalized', 'Position', [0.1, 0.1, 0.8, 0.8]);
set(gcf, 'Color', [1 1 1]);  % ensure white figure background
ax = subplot(2,2,[1,3]);
set(ax, 'Position', [0.05, 0.1, 0.65, 0.85]);
set(ax, 'Color', [1 1 1]);   % white axes background

hold(ax, 'on');
grid(ax, 'on');
axis(ax, 'equal');
rotate3d(ax, 'on');
xlabel(ax, 'X (m)', 'FontSize', 16); ylabel(ax, 'Y (m)', 'FontSize', 16); zlabel(ax, 'Z (m)', 'FontSize', 16);
view(ax, 3);
title(ax, sprintf('Multi-path Multi-UAV Obstacle Avoidance Planning (%d threat zones)', size(threat,1)), 'FontSize', 18);

% Colored threat zones
[xsph, ysph, zsph] = sphere(20);
threatColors = jet(size(threat,1)); % jet colormap
threatHandles = gobjects(numThreats, 1); % graphic handles for threats
threatTextHandles = gobjects(numThreats, 1); % text handles for threats

for i = 1:size(threat,1)
    % Draw 3D threat sphere
    threatHandles(i) = surf(ax, threat(i,1)+r(i)*xsph, threat(i,2)+r(i)*ysph, r(i)*zsph,...
        'EdgeColor','none', 'FaceAlpha',0.3, 'FaceColor',threatColors(i,:));
    
    % Label threat ID (larger font)
    threatTextHandles(i) = text(ax, threat(i,1), threat(i,2), r(i)+5, threat_ids{i}, ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 14, ...
        'BackgroundColor', [1,1,1]);
end

% Draw original waypoint routes
colors = lines(numPaths);
for pIdx = 1:numPaths
    plot3(ax, allRoutePts{pIdx}(:,1), allRoutePts{pIdx}(:,2), allRoutePts{pIdx}(:,3), ...
        'o-', 'LineWidth', 1.5, 'Color', colors(pIdx,:), ...
        'MarkerFaceColor', colors(pIdx,:), 'MarkerSize', 6, ...
        'DisplayName', sprintf('Path %d original waypoints', pIdx));
end

% Draw smoothed paths and UAVs
uavColors = jet(totalUAVs);
uavIdxGlobal = 0;
for pIdx = 1:numPaths
    nUAVs = uavCountPerPath(pIdx);
    for i = 1:nUAVs
        uavIdxGlobal = uavIdxGlobal + 1;
        % Smoothed trajectory
        plot3(ax, allSmoothPaths{pIdx}(:,1), allSmoothPaths{pIdx}(:,2), allSmoothPaths{pIdx}(:,3),...
            '--', 'LineWidth', 1.5, 'Color', uavColors(uavIdxGlobal,:), ...
            'DisplayName', sprintf('UAV %d smoothed trajectory', uavIdxGlobal));
        
        % Start marker
        startP = pathsStart(pIdx,:);
        plot3(ax, startP(1), startP(2), startP(3), 's', 'MarkerSize',12, ...
            'MarkerFaceColor', uavColors(uavIdxGlobal,:), ...
            'MarkerEdgeColor', 'k', ...
            'DisplayName', sprintf('UAV %d start', uavIdxGlobal));
        
        % Show delay (larger font)
        text(ax, startP(1)+5, startP(2)+5, startP(3)+5, ...
            sprintf('Delay: %d', uavDelays(uavIdxGlobal)), ...
            'FontSize', 12, 'Color', uavColors(uavIdxGlobal,:), ...
            'BackgroundColor', [1,1,1]);
    end
end

% Mark goal points
for pIdx = 1:numPaths
    endP = pathsEnd(pIdx,:);
    plot3(ax, endP(1), endP(2), endP(3), 'p', 'MarkerSize',15, ...
        'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'k', ...
        'DisplayName', 'Goal');
end

% --- Create legend that is split into 4 rows ---
% Collect plotted objects with DisplayName in plotting order
children = get(ax, 'Children');            % children: topmost first
children = flipud(children);               % flip to plotting order (first plotted first)
hasName = arrayfun(@(h) ~isempty(get(h,'DisplayName')) && ~strcmp(get(h,'DisplayName'),''), children);
handles = children(hasName);
labels  = arrayfun(@(h) get(h,'DisplayName'), handles, 'UniformOutput', false);
numEntries = numel(handles);
if numEntries == 0
    % fallback legend (nothing to show)
    lg = legend(ax, 'off');
else
    % compute number of columns so that legend has 4 rows
    numRows = 6;
    numCols = max(1, ceil(numEntries / numRows));
    lg = legend(ax, handles, labels, 'Location', 'northeastoutside', ...
                'NumColumns', numCols, 'FontSize', 14, 'Box', 'off', 'Interpreter', 'none');
end

xlim(ax, [min(x)-50, max(x)+50]);
ylim(ax, [min(y)-50, max(y)+50]);

% Plot convergence curve
figure(2); clf;
set(gcf, 'Units', 'normalized', 'Position', [0.15, 0.15, 0.7, 0.7]);
set(gcf, 'Color', [1 1 1]);
ax2 = subplot(1,1,1);
set(ax2, 'Position', [0.1, 0.1, 0.8, 0.8]);
set(ax2, 'Color', [1 1 1]);

hold(ax2, 'on');
grid(ax2, 'on');
plot(ax2, convCurve, 'b-', 'LineWidth', 1.8, 'MarkerSize', 4);
xlabel(ax2, 'Iterations', 'FontSize', 14);
ylabel(ax2, 'Best fitness', 'FontSize', 14);
title(ax2, 'DAOA Convergence Curve', 'FontSize', 16);
set(ax2, 'YScale', 'log', 'FontSize', 14);
text(ax2, 0.6, 0.9, sprintf('Final fitness: %.2f', bestFitness), ...
     'Units', 'normalized', 'FontSize', 12, 'BackgroundColor', [1,1,1]);
saveas(gcf, 'uav_convergence_curve.png');

% Plot delay distribution
figure(3); clf;
set(gcf, 'Units', 'normalized', 'Position', [0.1, 0.1, 0.8, 0.8]);
set(gcf, 'Color', [1 1 1]);
ax3 = subplot(1,1,1);
set(ax3, 'Position', [0.15, 0.15, 0.75, 0.75]);
set(ax3, 'Color', [1 1 1]);

hold(ax3, 'on');
grid(ax3, 'on');
bar(ax3, uavDelays, 'FaceColor', [0.5, 0.8, 0.9]);
xlabel(ax3, 'UAV Index', 'FontSize', 14);
ylabel(ax3, 'Delay (frames)', 'FontSize', 14);
title(ax3, 'UAV Takeoff Delay Distribution', 'FontSize', 16);
set(ax3, 'FontSize', 14);

for i = 1:totalUAVs
    text(ax3, i, uavDelays(i), num2str(uavDelays(i)), ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'BackgroundColor', [1,1,1], 'FontSize', 12);
end
saveas(gcf, 'uav_delay_distribution.png');

% Animation skipped for batch processing
% fprintf('Preparing animation demo...\n');
% figure(4); clf;
% ... (animation code commented out) ...
fprintf('Animation skipped.\n');

set(gcf, 'Position', [100, 100, 1200, 900], 'Name', 'Multi-UAV Dynamic Obstacle Avoidance Demo');
set(gcf, 'Color', [1 1 1]);
ax4 = axes;
hold(ax4, 'on'); grid(ax4, 'on'); axis(ax4, 'equal'); rotate3d(ax4, 'on');
set(ax4, 'Color', [1 1 1]);
xlabel(ax4, 'X (m)', 'FontSize', 16); ylabel(ax4, 'Y (m)', 'FontSize', 16); zlabel(ax4, 'Z (m)', 'FontSize', 16); 
view(ax4, 3);
title(ax4, sprintf('Multi-UAV Dynamic Obstacle Avoidance Demo (%d threats, %.0f%% dynamic)', size(threat,1), 100*mean(threat_types)), 'FontSize', 18);
set(ax4, 'FontSize', 14);

% Draw boundary rectangle
plot3(ax4, [x_min, x_max, x_max, x_min, x_min], [y_min, y_min, y_max, y_max, y_min], [0,0,0,0,0], '--k', 'LineWidth', 1.5);

% Create dynamic threat graphic objects
dynamicThreatHandles = gobjects(numThreats, 1);
dynamicThreatTextHandles = gobjects(numThreats, 1);
for i = 1:numThreats
    if threat_types(i) == 1
        % Dynamic threat - red
        dynamicThreatHandles(i) = surf(ax4, threat(i,1)+r(i)*xsph, threat(i,2)+r(i)*ysph, r(i)*zsph,...
            'EdgeColor','none', 'FaceAlpha',0.4, 'FaceColor', [1, 0.3, 0.3]);
    else
        % Static threat - blue
        dynamicThreatHandles(i) = surf(ax4, threat(i,1)+r(i)*xsph, threat(i,2)+r(i)*ysph, r(i)*zsph,...
            'EdgeColor','none', 'FaceAlpha',0.3, 'FaceColor', [0.3, 0.3, 1]);
    end
    
    % Label threat ID (larger font)
    dynamicThreatTextHandles(i) = text(ax4, threat(i,1), threat(i,2), r(i)+5, threat_ids{i}, ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 14, ...
        'Color', [0,0,0], 'BackgroundColor', [1,1,1]);
end

% Draw planned paths (as background)
for pIdx = 1:numPaths
    plot3(ax4, allSmoothPaths{pIdx}(:,1), allSmoothPaths{pIdx}(:,2), allSmoothPaths{pIdx}(:,3),...
        '--', 'LineWidth', 1, 'Color', [0.7, 0.7, 0.7]);
end

% Create UAV graphics
hUAVs = gobjects(totalUAVs,1);
hTexts = gobjects(totalUAVs,1);
uavPaths = cell(totalUAVs,1); % store actual flight paths

for i = 1:totalUAVs
    % UAV marker
    hUAVs(i) = plot3(ax4, nan, nan, nan, ...
        'o', 'MarkerSize', 10, 'MarkerFaceColor', uavColors(i,:), ...
        'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
    
    % UAV label (larger font)
    hTexts(i) = text(ax4, nan, nan, nan, sprintf('UAV%d', i), ...
        'FontSize', 14, 'FontWeight', 'bold', 'Color', 'k', ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
        'BackgroundColor', [1,1,1]);
    
    uavPaths{i} = []; % initialize
end

% Animation parameters
dt = 0.5; % time step (s)
maxTime = size(allUAVPaths{1},1) + max(uavDelays) + 20; % total animation frames

% Create video writer
videoName = 'MultiUAV_Dynamic_Avoidance_DAOA.mp4';
v = VideoWriter(videoName, 'MPEG-4');
v.FrameRate = 10;
open(v);

fprintf('Running animation...\n');
try
    for t = 1:maxTime
        % Update dynamic threats
        for k = 1:numThreats
            if threat_types(k) == 1
                % Move threat based on speed and direction
                dx = threat_speeds(k) * cos(threat_directions(k));
                dy = threat_speeds(k) * sin(threat_directions(k));
                
                % Check boundaries and bounce
                newX = threat(k,1) + dx;
                newY = threat(k,2) + dy;
                
                if newX < x_min || newX > x_max
                    threat_directions(k) = pi - threat_directions(k);
                    dx = -dx;
                end
                if newY < y_min || newY > y_max
                    threat_directions(k) = -threat_directions(k);
                    dy = -dy;
                end
                
                threat(k,1) = threat(k,1) + dx;
                threat(k,2) = threat(k,2) + dy;
                
                % Update graphics
                set(dynamicThreatHandles(k), 'XData', threat(k,1)+r(k)*xsph, ...
                    'YData', threat(k,2)+r(k)*ysph, 'ZData', r(k)*zsph);
                set(dynamicThreatTextHandles(k), 'Position', [threat(k,1), threat(k,2), r(k)+5]);
            end
        end
        
        % Update UAVs
        for i = 1:totalUAVs
            % Calculate effective frame index considering delay
            frameIdx = t - uavDelays(i);
            
            if frameIdx >= 1 && frameIdx <= size(allUAVPaths{i},1)
                % UAV is flying
                pos = allUAVPaths{i}(frameIdx,:);
                
                % Update marker
                set(hUAVs(i), 'XData', pos(1), 'YData', pos(2), 'ZData', pos(3));
                set(hTexts(i), 'Position', [pos(1), pos(2), pos(3)+5]);
                
                % Leave trail
                uavPaths{i} = [uavPaths{i}; pos];
                plot3(ax4, uavPaths{i}(:,1), uavPaths{i}(:,2), uavPaths{i}(:,3), ...
                    '-', 'Color', uavColors(i,:), 'LineWidth', 1);
                
            elseif frameIdx < 1
                % UAV waiting at start
                pos = allUAVPaths{i}(1,:);
                set(hUAVs(i), 'XData', pos(1), 'YData', pos(2), 'ZData', pos(3));
                set(hTexts(i), 'Position', [pos(1), pos(2), pos(3)+5]);
                
            elseif frameIdx > size(allUAVPaths{i},1)
                % UAV arrived at goal
                pos = allUAVPaths{i}(end,:);
                set(hUAVs(i), 'XData', pos(1), 'YData', pos(2), 'ZData', pos(3));
                set(hTexts(i), 'Position', [pos(1), pos(2), pos(3)+5]);
            end
        end
        
        title(ax4, sprintf('Time: %d (DAOA Schedule)', t), 'FontSize', 18);
        drawnow;
        
        frame = getframe(gcf);
        writeVideo(v, frame);
    end
catch ME
    warning('Animation generation failed: %s', ME.message);
end

close(v);
fprintf('Animation saved to %s\n', videoName);

%% --- Generate 2D X-Z Projection Plot ---
fprintf('Generating 2D X-Z Projection Plot...\n');
figure('Name', '2D X-Z Projection', 'NumberTitle', 'off', 'Color', 'w');
hold on;
grid on;
box on;

% 1. Plot Terrain Profile (Max Z along Y for each X)
% Since terrain is 3D, we project the maximum height at each X to represent the "skyline" or profile
% For better visualization, we can just plot the UAV paths and obstacles in X-Z plane
% But to show terrain avoidance, we need some terrain context. 
% Let's plot the profile of the mountain peaks.
% Extract mountain peaks from Gaussian model (not directly available here, but we have points)
% As a proxy, we use the obstacle data z-coordinates as reference for "ground/obstacle level"

% Plot dynamic obstacles as circles in X-Z
for k = 1:numThreats
   if threat_types(k) == 1
       % Current position at end of simulation
       pos = threat(k,:);
       radius = r(k);
       
       % Draw circle
       theta = 0:0.1:2*pi;
       x_circ = pos(1) + radius * cos(theta);
       z_circ = radius * sin(theta); % In X-Z projection, obstacle is on the ground or floating?
       % Assuming threats are floating spheres, Z center is at some height.
       % The 'threat' variable only has x,y. 'points' has z. 
       % Let's use the average altitude of the original data as a baseline or just plot them as columns?
       % The code uses 'r(k)*zsph' for ZData in 3D plot.
       % Let's assume threats are at Z=0 to Z=radius for visualization if altitude is not tracked dynamically in 'threat'
       % Actually, line 641: 'ZData', r(k)*zsph. This implies spheres centered at Z=0 in local coords?
       % No, 'threat' is 2D (x,y). Z is handled by sphere scaling.
       % Let's stick to plotting UAV trajectories first.
   end
end

% Plot UAV Paths
colors = lines(totalUAVs);
for i = 1:totalUAVs
    path = allUAVPaths{i};
    % Plot trajectory
    plot(path(:,1), path(:,3), '-', 'Color', colors(i,:), 'LineWidth', 2, 'DisplayName', sprintf('UAV %d', i));
    
    % Plot Start and End
    plot(path(1,1), path(1,3), 'o', 'Color', colors(i,:), 'MarkerFaceColor', colors(i,:), 'MarkerSize', 8, 'HandleVisibility', 'off');
    plot(path(end,1), path(end,3), '^', 'Color', colors(i,:), 'MarkerFaceColor', colors(i,:), 'MarkerSize', 8, 'HandleVisibility', 'off');
end

% Add a dummy terrain profile for visualization context (e.g., a baseline)
y_lim = ylim;
area([min(xlim) max(xlim)], [0 0], 'FaceColor', [0.8 0.8 0.8], 'EdgeColor', 'none', 'DisplayName', 'Ground Level');

xlabel('X Position (m)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Altitude Z (m)', 'FontSize', 12, 'FontWeight', 'bold');
title('UAV Trajectories: X-Z Elevation View', 'FontSize', 14, 'FontWeight', 'bold');
legend('show', 'Location', 'best');

% Add safety threshold line (e.g., min altitude)
yline(50, 'r--', 'Safety Altitude (50m)', 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');

set(gca, 'FontSize', 12);
axis tight;
% Enforce reasonable aspect ratio or limits if needed

% Save the figure
saveas(gcf, 'uav_xz_projection.png');
fprintf('Saved 2D X-Z Projection to uav_xz_projection.png\n');


%% --- Helper functions ---
function pts = generateTangentPoints(threat, r)
    delta = 20;
    n = size(threat,1);
    pts = zeros(n*8,3);
    idx = 1;
    angles = 0:pi/4:2*pi-pi/4;
    for k = 1:size(threat,1)
        C = [threat(k,:), 0];
        R = r(k) + delta;
        for a = angles
            pts(idx,:)   = C + [R*cos(a), R*sin(a), 0];
            idx = idx + 1;
        end
    end
    pts = pts(1:idx-1,:);
end

function flag = segmentIntersects(A, B, threat, r)
    flag = false;
    v = B - A;
    len = norm(v);
    if len == 0, return; end
    v = v / len;
    for k = 1:size(threat,1)
        C = [threat(k,:), 0];
        R = r(k);
        w = C - A;
        proj = dot(w, v);
        if proj <= 0, dist = norm(C - A);
        elseif proj >= len, dist = norm(C - B);
        else, perp = w - proj*v; dist = norm(perp);
        end
        if dist < R, flag = true; return; end
    end
end

function [dist, prev] = dijkstra_shortest(G, s, t)
    n = size(G,1);
    dist = inf(1,n); dist(s) = 0;
    prev = zeros(1,n);
    visited = false(1,n);
    for i = 1:n
        minDist = inf; u = -1;
        for j = 1:n
            if ~visited(j) && dist(j) < minDist
                minDist = dist(j); u = j;
            end
        end
        if u == -1 || u == t, break; end
        visited(u) = true;
        for v = 1:n
            if ~visited(v) && G(u,v) < inf
                alt = dist(u) + G(u,v);
                if alt < dist(v)
                    dist(v) = alt; prev(v) = u;
                end
            end
        end
    end
end

function length = calculatePathLength(path)
    length = 0;
    for i = 1:size(path,1)-1
        length = length + norm(path(i,:) - path(i+1,:));
    end
end

function fitness = evaluateSchedule(delays, allUAVPaths, conflictFrameMat, numFrames, safeDist)
    delays = max(0, round(delays));
    totalUAVs = numel(delays);
    flightTimes = zeros(totalUAVs,1);
    for i = 1:totalUAVs, flightTimes(i) = numFrames + delays(i); end
    maxTime = max(flightTimes);
    conflictPenalty = 0;
    for i = 1:totalUAVs-1
        for j = i+1:totalUAVs
            if ~isempty(conflictFrameMat{i,j})
                startI = delays(i); endI = delays(i) + numFrames;
                startJ = delays(j); endJ = delays(j) + numFrames;
                overlapStart = max(startI, startJ);
                overlapEnd = min(endI, endJ);
                if overlapStart < overlapEnd
                    for t = overlapStart:overlapEnd
                        frameI = t - delays(i); frameJ = t - delays(j);
                        if frameI >= 1 && frameI <= numFrames && frameJ >= 1 && frameJ <= numFrames
                            posI = allUAVPaths{i}(round(frameI),:);
                            posJ = allUAVPaths{j}(round(frameJ),:);
                            if norm(posI - posJ) < safeDist
                                conflictPenalty = conflictPenalty + 1000 * (safeDist - norm(posI - posJ));
                            end
                        end
                    end
                end
            end
        end
    end
    fitness = maxTime + conflictPenalty;
end

function pIdx = uavIndexToPath(uavIdx, uavCountPerPath)
    cumCounts = cumsum(uavCountPerPath(:).');
    pIdx = find(uavIdx <= cumCounts, 1, 'first');
    if isempty(pIdx), error('uavIndexToPath: cannot find path for UAV %d', uavIdx); end
end

function newPath = enforceThreatAvoidanceOnPath(path, threat, r, margin)
    if isempty(path), newPath = path; return; end
    newPath = path; N = size(path,1);
    for it = 1:5
        violated = false;
        for i = 2:N-1
            pt = newPath(i,1:2);
            for k = 1:size(threat,1)
                dist = norm(pt - threat(k,:));
                thresh = r(k) + margin;
                if dist < thresh
                    violated = true;
                    dir = pt - threat(k,:);
                    if norm(dir) < 1e-6, ang = rand*2*pi; dir = [cos(ang), sin(ang)];
                    else, dir = dir / norm(dir); end
                    newPath(i,1:2) = threat(k,:) + (thresh) * dir;
                end
            end
        end
        for i = 2:N-1, newPath(i,:) = 0.5*newPath(i,:) + 0.25*(newPath(i-1,:) + newPath(i+1,:)); end
        if ~violated, break; end
    end
    for i = 2:N-1
        pt = newPath(i,1:2);
        for k = 1:size(threat,1)
            dist = norm(pt - threat(k,:));
            thresh = r(k) + margin;
            if dist < thresh
                dir = pt - threat(k,:);
                if norm(dir) < 1e-6, ang = rand*2*pi; dir = [cos(ang), sin(ang)];
                else, dir = dir / norm(dir); end
                newPath(i,1:2) = threat(k,:) + thresh * dir;
            end
        end
    end
end
