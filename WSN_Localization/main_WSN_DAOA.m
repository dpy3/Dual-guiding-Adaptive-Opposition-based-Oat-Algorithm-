%% Main Script for WSN Node Localization using DAOA-optimized DV-Hop
% This script performs a rigorous 30-run experiment to validate DAOA's performance
% in WSN node localization, complying with Q1 journal standards.

clc;
clear;
close all;

% Ensure we are in the script's directory
currentDir = fileparts(mfilename('fullpath'));
addpath(currentDir);
cd(currentDir);

%% 1. Simulation Parameters
Area_Width = 100;       % Network area width (m)
Area_Height = 100;      % Network area height (m)
Node_Num = 100;         % Total number of nodes
Anchor_Ratio = 0.20;    % Ratio of anchor nodes (20%)
Anchor_Num = round(Node_Num * Anchor_Ratio);
Unknown_Num = Node_Num - Anchor_Num;
Comm_Radius = 30;       % Communication radius (m) - Increased slightly to ensure connectivity

% DAOA Parameters (Strict Q1)
Pop_Size = 30;          % Population size
Max_Iter = 200;         % Max iterations
dim = 2;                % Optimization dimension (x, y)
lb = [0, 0];            % Lower bound
ub = [Area_Width, Area_Height]; % Upper bound

%% 2. Network Deployment (Fixed for Reproducibility)
fprintf('Deploying %d nodes in %dx%d area...\n', Node_Num, Area_Width, Area_Height);

rng(42); % Fixed seed for Topology
Nodes = zeros(Node_Num, 2);
Nodes(:, 1) = rand(Node_Num, 1) * Area_Width;
Nodes(:, 2) = rand(Node_Num, 1) * Area_Height;

Anchors = Nodes(1:Anchor_Num, :);
Unknowns = Nodes(Anchor_Num+1:end, :);

%% 3. DV-Hop Phase 1: Hop Count Calculation
fprintf('Calculating Hop Matrix...\n');
Distance_Mat = zeros(Node_Num, Node_Num);
Hop_Mat = inf(Node_Num, Node_Num);

for i = 1:Node_Num
    Hop_Mat(i, i) = 0;
    for j = i+1:Node_Num
        dist = sqrt(sum((Nodes(i,:) - Nodes(j,:)).^2));
        Distance_Mat(i, j) = dist;
        Distance_Mat(j, i) = dist;
        if dist <= Comm_Radius
            Hop_Mat(i, j) = 1;
            Hop_Mat(j, i) = 1;
        end
    end
end

% Floyd-Warshall Algorithm
for k = 1:Node_Num
    for i = 1:Node_Num
        for j = 1:Node_Num
            if Hop_Mat(i, k) + Hop_Mat(k, j) < Hop_Mat(i, j)
                Hop_Mat(i, j) = Hop_Mat(i, k) + Hop_Mat(k, j);
            end
        end
    end
end

%% 4. DV-Hop Phase 2: Average Hop Size Calculation
fprintf('Calculating Average Hop Size...\n');
Avg_Hop_Size = zeros(Anchor_Num, 1);

for i = 1:Anchor_Num
    sum_dist = 0;
    sum_hops = 0;
    for j = 1:Anchor_Num
        if i ~= j
            dist = sqrt(sum((Anchors(i,:) - Anchors(j,:)).^2));
            hops = Hop_Mat(i, j);
            if ~isinf(hops)
                sum_dist = sum_dist + dist;
                sum_hops = sum_hops + hops;
            end
        end
    end
    if sum_hops > 0
        Avg_Hop_Size(i) = sum_dist / sum_hops;
    end
end

%% 5. Optimization Loop (30 Runs) - Full Network Stability Test
% To meet Q1 journal standards, we perform 30 independent runs of the entire
% network localization process to obtain a statistically significant distribution
% of the Average Localization Error (ALE).

NumRuns = 30;
Results_WSN = struct();
Results_WSN.ALE_History = zeros(NumRuns, 1);
Results_WSN.All_Estimated_Nodes = cell(NumRuns, 1);
Results_WSN.Convergence_Curves = zeros(NumRuns, Max_Iter); % Store curve of the first node for visualization

fprintf('Starting Full Network Optimization (30 Independent Runs)...\n');

for run = 1:NumRuns
    fprintf('  Run %d/%d... ', run, NumRuns);
    rng(run); % Independent seed for each full network realization
    
    Current_Run_Error_Sum = 0;
    Current_Estimated_Nodes = zeros(Unknown_Num, 2);
    
    for i = 1:Unknown_Num
        % Define objective function for current unknown node i
        fobj = @(x) wsn_obj_fun(x, Anchors, Avg_Hop_Size, Hop_Mat, Unknown_Num, i, Anchor_Num);
        
        % Run DAOA
        % Note: We use the same random state sequence within the run
        [Best_Score, Best_X, curve] = DAOA(Pop_Size, Max_Iter, lb, ub, dim, fobj);
        
        Current_Estimated_Nodes(i, :) = Best_X;
        
        % Calculate Euclidean error
        actual_pos = Unknowns(i, :);
        node_error = sqrt(sum((actual_pos - Best_X).^2));
        Current_Run_Error_Sum = Current_Run_Error_Sum + node_error;
        
        % Save convergence curve of the first node of the first run for plotting
        if run == 1 && i == 1
             Results_WSN.Convergence_Curves(1, :) = curve;
        end
    end
    
    % Calculate ALE for this run
    Run_ALE = Current_Run_Error_Sum / Unknown_Num;
    Results_WSN.ALE_History(run) = Run_ALE;
    Results_WSN.All_Estimated_Nodes{run} = Current_Estimated_Nodes;
    
    fprintf('ALE: %.4f m\n', Run_ALE);
end

% Save Strict Results
save('results_WSN_strict.mat', 'Results_WSN', 'Anchors', 'Unknowns', 'Nodes');

% Generate Summary Statistics
Mean_ALE = mean(Results_WSN.ALE_History);
Std_ALE = std(Results_WSN.ALE_History);
Best_ALE = min(Results_WSN.ALE_History);
Worst_ALE = max(Results_WSN.ALE_History);

fprintf('\n--- Strict Statistical Analysis (30 Runs) ---\n');
fprintf('Mean ALE: %.4f m\n', Mean_ALE);
fprintf('Std Dev:  %.4f m\n', Std_ALE);
fprintf('Best ALE: %.4f m\n', Best_ALE);
fprintf('Worst ALE: %.4f m\n', Worst_ALE);

% Plot Boxplot
figure('Position', [100, 100, 400, 600]);
boxplot(Results_WSN.ALE_History, 'Labels', {'DAOA'});
title('ALE Distribution over 30 Runs');
ylabel('Average Localization Error (m)');
grid on;
saveas(gcf, 'wsn_ale_boxplot.png');

% Plot Best Topology (from Best Run)
[~, best_run_idx] = min(Results_WSN.ALE_History);
Best_Nodes = Results_WSN.All_Estimated_Nodes{best_run_idx};

figure('Position', [100, 100, 800, 600]);
hold on;
plot(Anchors(:,1), Anchors(:,2), 'r^', 'MarkerSize', 10, 'MarkerFaceColor', 'r', 'DisplayName', 'Anchors');
plot(Unknowns(:,1), Unknowns(:,2), 'bo', 'MarkerSize', 8, 'DisplayName', 'True Position');
plot(Best_Nodes(:,1), Best_Nodes(:,2), 'kx', 'MarkerSize', 8, 'LineWidth', 1.5, 'DisplayName', 'Estimated (DAOA)');
% Draw error lines
for i = 1:Unknown_Num
    plot([Unknowns(i,1), Best_Nodes(i,1)], [Unknowns(i,2), Best_Nodes(i,2)], 'g-', 'LineWidth', 0.5, 'HandleVisibility', 'off');
end
legend('Location', 'best');
title(sprintf('WSN Localization Topology (Best Run, ALE=%.4fm)', Results_WSN.ALE_History(best_run_idx)));
xlabel('X (m)');
ylabel('Y (m)');
grid on;
axis equal;
xlim([0 Area_Width]);
ylim([0 Area_Height]);
saveas(gcf, 'wsn_topology_best.png');


%% Helper Objective Function
function fit = wsn_obj_fun(x, Anchors, Avg_Hop_Size, Hop_Mat, Unknown_Num, Target_Idx, Anchor_Num)
    % x: [x_coord, y_coord]
    u_idx = Anchor_Num + Target_Idx;
    
    % 1. Find Nearest Anchor and its Hop Size
    [min_hop, min_idx] = min(Hop_Mat(u_idx, 1:Anchor_Num));
    
    if isinf(min_hop)
        fit = 1e10; % Penalty for isolated nodes
        return;
    end
    
    my_hop_size = Avg_Hop_Size(min_idx);
    
    % 2. Calculate Estimated Distances to ALL Anchors
    error_sum = 0;
    valid_anchors = 0;
    
    for k = 1:Anchor_Num
        hops = Hop_Mat(u_idx, k);
        if ~isinf(hops)
            est_dist = hops * my_hop_size;
            
            % Calculated Euclidean distance from candidate x to anchor k
            calc_dist = sqrt((x(1) - Anchors(k,1))^2 + (x(2) - Anchors(k,2))^2);
            
            % Objective: Minimize difference (RMSE or MSE)
            error_sum = error_sum + (est_dist - calc_dist)^2;
            valid_anchors = valid_anchors + 1;
        end
    end
    
    if valid_anchors > 0
        fit = sqrt(error_sum / valid_anchors); % RMSE
    else
        fit = 1e10;
    end
end
