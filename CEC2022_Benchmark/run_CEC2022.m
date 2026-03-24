% main.m - Benchmarking multiple metaheuristics on CEC2022 functions
clc;
clear;
close all;

%% Parameters
nPop     = 30;    % population size
Max_iter = 5;     % max number of iterations
dim      = 20;    % dimension (e.g., 2, 10, 20)

% Select CEC2022 test function
Function_name = 9;  % integer in [1,12]
[lb, ub, dim, fobj] = Get_Functions_cec2022(Function_name, dim);

% Repeat runs to compute averages
numRuns = 30;

%% Algorithms to compare
% Each row: {function_handle, algorithm_name}
algorithms = { ...
    @WOA,  "WOA"; ...
    @HHO,  "HHO"; ...
    @GOOSE,"GOOSE"; ...
    @AOO,  "AOO"; ...
    @DAOA, "DAOA"; ...
    %@SCA,  "SCA"; ...
    @ALO,  "ALO"; ...
    @BA,   "BA"; ...
    @GSA,  "GSA"; ...
};

numAlgos = size(algorithms, 1);

%% Pre-allocate storage
Optimal_results = struct();
for i = 1:numAlgos
    Optimal_results(i).Algorithm     = algorithms{i,2};
    Optimal_results(i).BestScores    = zeros(1, numRuns);       % best score per run
    Optimal_results(i).Convergence   = zeros(numRuns, Max_iter);% convergence curve per run
    Optimal_results(i).RunTime       = zeros(1, numRuns);       % runtime per run (s)
end

%% Run experiments and record results
for i = 1:numAlgos
    algoFunc = algorithms{i,1};
    algoName = algorithms{i,2};
    fprintf('Running %s ...\n', algoName);
    
    for runIdx = 1:numRuns
        rng('shuffle');  % different seed
        tic;
        
        % Call algorithm
        [bestScore, bestPos, convCurve] = algoFunc(nPop, Max_iter, lb, ub, dim, fobj);
        
        runTime = toc;
        
        % Store
        Optimal_results(i).BestScores(runIdx)   = bestScore;
        Optimal_results(i).Convergence(runIdx,:) = convCurve;
        Optimal_results(i).RunTime(runIdx)      = runTime;
    end
    
    % Compute average/min/std of best scores
    Optimal_results(i).AvgBestScore = mean(Optimal_results(i).BestScores);
    Optimal_results(i).MinBestScore = min(Optimal_results(i).BestScores);
    Optimal_results(i).StdBestScore = std(Optimal_results(i).BestScores);
    
    % Average convergence curve over runs
    Optimal_results(i).AvgConvergence = mean(Optimal_results(i).Convergence, 1);
    
    % Average runtime
    Optimal_results(i).AvgTime = mean(Optimal_results(i).RunTime);
end

%% Display summary (avg best, global best, avg time)
fprintf('\n===== Optimization Summary (F%d, dim=%d, MaxIter=%d, PopSize=%d) =====\n', ...
        Function_name, dim, Max_iter, nPop);
fprintf('%-10s %-20s %-20s %-15s\n', 'Algorithm', 'Avg Best', 'Global Best (best)', 'Avg Time(s)');
for i = 1:numAlgos
    algName = Optimal_results(i).Algorithm;
    avgBS   = Optimal_results(i).AvgBestScore;
    minBS   = Optimal_results(i).MinBestScore;
    avgT    = Optimal_results(i).AvgTime;
    fprintf('%-10s %-20.3e %-20.3e %-15.3f\n', ...
            algName, avgBS, minBS, avgT);
end

%% Plot average convergence curves
figure('Color', [1 1 1], 'Position', [500, 500, 600, 500]);
colors  = lines(numAlgos);
markers = {'o','s','d','^','v','>','<','p'};

% Decide whether to use semilog-y
useLog = true;
if any(Function_name == [9,11,16])
    useLog = false;
end

hold on;
for i = 1:numAlgos
    avgCurve = Optimal_results(i).AvgConvergence;
    if useLog
        semilogy(1:Max_iter, avgCurve, ...
            'Color', colors(i,:), ...
            'Marker', markers{i}, ...
            'MarkerIndices', 1:100:Max_iter, ...
            'LineWidth', 1.5);
    else
        plot(1:Max_iter, avgCurve, ...
            'Color', colors(i,:), ...
            'Marker', markers{i}, ...
            'MarkerIndices', 1:100:Max_iter, ...
            'LineWidth', 1.5);
    end
end
grid on;
title(sprintf('F%d Convergence (Dim=%d)', Function_name, dim), 'FontSize', 16);
xlabel('Iteration', 'FontSize', 16);
ylabel('Fitness Value', 'FontSize', 16);

legend({Optimal_results.Algorithm}, 'Location', 'bestoutside', 'FontSize', 14);

% done

hold off;

%% Optional: save results
% save(sprintf('F%d_dim%d_results.mat', Function_name, dim), 'Optimal_results');
