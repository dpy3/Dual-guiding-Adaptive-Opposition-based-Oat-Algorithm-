
% run_page_count_experiments.m
clear; clc;

addpath('e:\postgraduate\first year\DAOA\2025年新智能优化算法-动麦优化算法');
% Load Benchmark
Function_num = 5; 
dim = 20;
[lb,ub,dim,fobj] = Get_Functions_cec2022(Function_num, dim);
Max_iter = 500;
num_runs = 30; % Full experiment runs

% 1. Sensitivity Analysis (Population Size)
pop_sizes = [30, 50, 100];
sensitivity_results = zeros(length(pop_sizes), Max_iter);

fprintf('Running Sensitivity Analysis on F%d...\n', Function_num);
for k = 1:length(pop_sizes)
    N = pop_sizes(k);
    curves = zeros(num_runs, Max_iter);
    parfor i = 1:num_runs
        % Standard DAOA (strategies=all true)
        strategies = struct('OBL', true, 'Gaussian', true, 'DynamicProb', true, 'DualGuiding', true);
        [~,~,curve] = DAOA_ablation(N, Max_iter, lb, ub, dim, fobj, strategies);
        curves(i,:) = curve;
    end
    sensitivity_results(k,:) = mean(curves, 1);
    fprintf('Pop Size %d done.\n', N);
end

% 2. Ablation Study
pop_size = 30; % Standard
ablation_configs = {
    'Full DAOA', struct('OBL', true, 'Gaussian', true, 'DynamicProb', true, 'DualGuiding', true);
    'No OBL', struct('OBL', false, 'Gaussian', true, 'DynamicProb', true, 'DualGuiding', true);
    'No Gaussian', struct('OBL', true, 'Gaussian', false, 'DynamicProb', true, 'DualGuiding', true);
    'No Dual Guiding', struct('OBL', true, 'Gaussian', true, 'DynamicProb', true, 'DualGuiding', false)
};

ablation_results = zeros(size(ablation_configs, 1), Max_iter);

fprintf('Running Ablation Study on F%d...\n', Function_num);
for k = 1:size(ablation_configs, 1)
    name = ablation_configs{k, 1};
    strat = ablation_configs{k, 2};
    curves = zeros(num_runs, Max_iter);
    parfor i = 1:num_runs
        [~,~,curve] = DAOA_ablation(pop_size, Max_iter, lb, ub, dim, fobj, strat);
        curves(i,:) = curve;
    end
    ablation_results(k,:) = mean(curves, 1);
    fprintf('%s done.\n', name);
end

save('page_count_results.mat', 'sensitivity_results', 'ablation_results', 'pop_sizes', 'ablation_configs');
fprintf('Experiments completed. Results saved to page_count_results.mat\n');
