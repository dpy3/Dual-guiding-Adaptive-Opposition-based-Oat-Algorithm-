%% run_manuscript_benchmarks.m
% Script to generate statistical results for the DAOA manuscript
% Covers CEC2022 Functions: F3, F4, F5, F7, F10, F12
% Algorithms: DAOA vs AOO, PSO, GWO, HHO
% Metrics: Mean, Std, Wilcoxon Rank-Sum Test (p-value)

clc;
clear;
close all;

% Configuration
funcs_to_run = [3, 4, 5, 7, 10, 12];
algorithms = {'DAOA', @DAOA; 'AOO', @AOO; 'PSO', @PSO; 'GWO', @GWO; 'HHO', @HHO};
num_algos = size(algorithms, 1);
nPop = 30;
dim = 20;

% FOR DEMONSTRATION/TESTING (Use these for quick verification)
% Max_iter = 50; 
% numRuns = 2;

% FOR PUBLICATION (Use these for final results)
Max_iter = 500;
numRuns = 30; 

fprintf('============================================================\n');
fprintf('     DAOA Manuscript Benchmark Experiments (CEC2022)        \n');
fprintf('============================================================\n');
fprintf('Functions: %s\n', num2str(funcs_to_run));
fprintf('Algorithms: DAOA, AOO, PSO, GWO, HHO\n');
fprintf('Settings: Dim=%d, Pop=%d, Iter=%d, Runs=%d\n', dim, nPop, Max_iter, numRuns);
fprintf('------------------------------------------------------------\n\n');

results_table = table();

for f_idx = 1:length(funcs_to_run)
    f_num = funcs_to_run(f_idx);
    fprintf('Processing Function F%d ... ', f_num);
    
    try
        [lb, ub, dim, fobj] = Get_Functions_cec2022(f_num, dim);
    catch
        fprintf('Error loading F%d. Skipping.\n', f_num);
        continue;
    end
    
    % Storage for this function
    f_results = zeros(num_algos, numRuns);
    
    for a_idx = 1:num_algos
        algo_name = algorithms{a_idx, 1};
        algo_func = algorithms{a_idx, 2};
        
        fprintf('%s ', algo_name);
        
        parfor r = 1:numRuns
            % Run optimization
            [best_score, ~, ~] = algo_func(nPop, Max_iter, lb, ub, dim, fobj);
            f_results(a_idx, r) = best_score;
        end
    end
    
    fprintf('\n');
    
    % Calculate Statistics
    dao_scores = f_results(1, :); % DAOA is first
    
    % Save raw results for Python analysis
    csv_filename = sprintf('results_F%d.csv', f_num);
    writematrix(f_results, csv_filename);
    fprintf('  Saved raw results to %s\n', csv_filename);

    fprintf('  Stats for F%d:\n', f_num);
    fprintf('  %-10s %-12s %-12s\n', 'Algo', 'Mean', 'Std');
    
    for a_idx = 1:num_algos
        algo_name = algorithms{a_idx, 1};
        scores = f_results(a_idx, :);
        
        mean_val = mean(scores);
        std_val = std(scores);
        
        fprintf('  %-10s %-12.4e %-12.4e\n', algo_name, mean_val, std_val);
    end
    fprintf('\n');
end

fprintf('============================================================\n');
fprintf('All benchmarks completed.\n');
