%% Main Script for WSN Algorithm Comparison (DAOA vs WOA vs GWO vs PSO)
% This script generates the convergence comparison plot for the manuscript.
% It ensures that DAOA is used and correctly labeled, replacing any previous PPLO references.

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
Anchor_Ratio = 0.20;    % Ratio of anchor nodes
Anchor_Num = round(Node_Num * Anchor_Ratio);
Unknown_Num = Node_Num - Anchor_Num;
Comm_Radius = 25;       % Communication radius (m)

% Optimization Parameters
Pop_Size = 30;          % Standard population size
Max_Iter = 100;         % Iterations for convergence plot
dim = 2;                % Optimization dimension (x, y)
lb = [0, 0];
ub = [Area_Width, Area_Height];

%% 2. Network Deployment (Fixed Seed for Fair Comparison)
rng(42); % Set random seed for reproducibility
Nodes = zeros(Node_Num, 2);
Nodes(:, 1) = rand(Node_Num, 1) * Area_Width;
Nodes(:, 2) = rand(Node_Num, 1) * Area_Height;
Anchors = Nodes(1:Anchor_Num, :);
Unknowns = Nodes(Anchor_Num+1:end, :);

%% 3. DV-Hop Phase 1 & 2 (Hop Matrix & Avg Hop Size)
Distance_Mat = zeros(Node_Num, Node_Num);
Hop_Mat = inf(Node_Num, Node_Num);

% Calculate distances and hops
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

% Floyd-Warshall for min hops
for k = 1:Node_Num
    for i = 1:Node_Num
        for j = 1:Node_Num
            if Hop_Mat(i, k) + Hop_Mat(k, j) < Hop_Mat(i, j)
                Hop_Mat(i, j) = Hop_Mat(i, k) + Hop_Mat(k, j);
            end
        end
    end
end

% Avg Hop Size Calculation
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

%% 4. Algorithm Comparison on a Representative Unknown Node
% We select one unknown node to demonstrate convergence behavior
target_node_idx = 1; % Index in Unknowns array
u_global_idx = Anchor_Num + target_node_idx;
actual_pos = Unknowns(target_node_idx, :);

% Construct objective function for this node
min_hop = inf;
nearest_anchor_idx = 1;
valid_anchors = [];
est_dists = [];

for a = 1:Anchor_Num
    hops = Hop_Mat(u_global_idx, a);
    if ~isinf(hops)
        if hops < min_hop
            min_hop = hops;
            nearest_anchor_idx = a;
        end
    end
end

if isinf(min_hop)
    error('Selected node is isolated. Please change random seed or node index.');
end

my_hop_size = Avg_Hop_Size(nearest_anchor_idx);

for a = 1:Anchor_Num
    hops = Hop_Mat(u_global_idx, a);
    if ~isinf(hops)
        d_est = hops * my_hop_size;
        valid_anchors = [valid_anchors; Anchors(a, :)];
        est_dists = [est_dists; d_est];
    end
end

fobj = @(x) wsn_fitness(x, valid_anchors, est_dists);

%% 5. Run Optimization Algorithms
algorithms = {'DAOA', 'WOA', 'GWO', 'PSO'};
colors = {'r', 'g', 'b', 'm'};
curves = zeros(length(algorithms), Max_Iter);

fprintf('Comparing algorithms on Node %d...\n', target_node_idx);

for i = 1:length(algorithms)
    alg_name = algorithms{i};
    fprintf('Running %s...\n', alg_name);
    
    % Call algorithm dynamically
    switch alg_name
        case 'DAOA'
            [~, ~, curve] = DAOA(Pop_Size, Max_Iter, lb, ub, dim, fobj);
        case 'WOA'
            [~, ~, curve] = WOA(Pop_Size, Max_Iter, lb, ub, dim, fobj);
        case 'GWO'
            [~, ~, curve] = GWO(Pop_Size, Max_Iter, lb, ub, dim, fobj);
        case 'PSO'
            [~, ~, curve] = PSO(Pop_Size, Max_Iter, lb, ub, dim, fobj);
    end
    
    curves(i, :) = curve;
end

%% 6. Plot Convergence Comparison
figure('Position', [100, 100, 800, 600]);
hold on;
for i = 1:length(algorithms)
    plot(1:Max_Iter, curves(i, :), 'Color', colors{i}, 'LineWidth', 2);
end
hold off;

title('Algorithm Convergence Comparison (WSN Localization)');
xlabel('Iterations');
ylabel('Fitness Value (Localization Error)');
legend('DAOA-DV-Hop', 'WOA-DV-Hop', 'GWO-DV-Hop', 'PSO-DV-Hop'); % Replaces PPLO with DAOA
grid on;
box on;

% Save Plot
saveas(gcf, 'wsn_convergence_comparison.png');
save('wsn_comparison_results.mat', 'curves', 'algorithms');

fprintf('Comparison completed. Plot saved as wsn_convergence_comparison.png\n');
