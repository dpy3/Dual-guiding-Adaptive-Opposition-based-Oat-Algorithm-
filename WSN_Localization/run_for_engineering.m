function run_for_engineering()
    clc;
    clear;
    close all;

    %% �����㷨·��
    % addpath('C:/Your_Algorithm_Path');

    %% ��������
    type = 1; % 1: Pressure Vessel Design (Classic Benchmark)
    [lb_raw, ub_raw, dim, fobj] = Engineering_Problems(type);
    
    % �߽��׼��������ȷ�� lb �� ub Ϊ������
    if iscolumn(lb_raw)
        lb = lb_raw';
    else
        lb = lb_raw;
    end
    if iscolumn(ub_raw)
        ub = ub_raw';
    else
        ub = ub_raw;
    end
    % ����߽��������ȴ���1����ȡ��һ��ֵ��ΪͳһԼ��������ʵ�����������
    if length(lb) > 1 || length(ub) > 1
        warning('ʹ�õ�һ���߽�ֵ��ΪͳһԼ��');
        lb = lb(1);
        ub = ub(1);
    end

    nPop = 50;             % ��Ⱥ��
    Max_iter = 1000;       % 最大迭代次数 (提升至1000以保证收敛精度)
    n_runs = 30;           % ÿ���㷨���д���

    %% 算法列表（根据实际情况添加使用的算法）
    algorithms = {'DAOA', 'WOA', 'GSA', 'SCA', 'HHO'}; % 仅保留部分代表性算法以节省时间，完整实验可添加更多
    numAlgos = length(algorithms);

    % 预定义颜色（每个算法固定一种颜色，用于绘图）
    algorithm_colors = [...
        1, 0, 0;         % DAOA - 红色 (Red)
        0.85, 0.10, 0.30; % WOA
        0, 0, 0;         % GSA
        0.50, 0, 0.50;    % SCA
        0, 0.80, 0.80];   % HHO

    %% ����洢����
    % final_fitness: �洢ÿ���㷨�� n_runs �����е�������Ӧֵ���У����д������У��㷨��
    final_fitness = zeros(n_runs, numAlgos);
    % all_convergence: cell ���飬ÿ��Ԫ��Ϊ n_runs x Max_iter �ľ������ڴ洢ÿ���㷨�������е���������
    all_convergence = cell(numAlgos, 1);
    for j = 1:numAlgos
        all_convergence{j} = zeros(n_runs, Max_iter);
    end

    %% ���Ż�ѭ�������Ե�������������ж�����У�
    fprintf('�����������У�type = %d��...\n', type);
    for run = 1:n_runs
        fprintf('Run %d/%d...\n', run, n_runs);
        for alg_idx = 1:numAlgos
            alg_name = algorithms{alg_idx};
            try
                % �����㷨���������践��ֵΪ [best_sol, best_fit, conv_curve]
                [~, best_fit, conv_curve] = feval(alg_name, nPop, Max_iter, lb, ub, dim, fobj);
                
                % ��׼���������߳��ȣ�������� Max_iter����������һ��ֵ��������ض�
                if length(conv_curve) < Max_iter
                    conv_curve(end+1:Max_iter) = conv_curve(end);
                elseif length(conv_curve) > Max_iter
                    conv_curve = conv_curve(1:Max_iter);
                end
                
                final_fitness(run, alg_idx) = best_fit(end);
                all_convergence{alg_idx}(run, :) = conv_curve;
            catch ME
                fprintf('�㷨 %s ����ʧ��, run = %d: %s\n', alg_name, run, ME.message);
                final_fitness(run, alg_idx) = NaN;
                all_convergence{alg_idx}(run, :) = NaN(1, Max_iter);
            end
        end
    end

    %% ����ͳ�����ݣ�������Ӧֵ�ľ�ֵ�ͱ�׼�
    summaryTable = zeros(numAlgos, 2);  % ��1: Mean, ��2: Std
    for j = 1:numAlgos
        validIdx = ~isnan(final_fitness(:, j));
        summaryTable(j, 1) = mean(final_fitness(validIdx, j));
        summaryTable(j, 2) = std(final_fitness(validIdx, j));
    end

    %% ���ͳ�ƽ�������� Table 9 ��ʽ��
    fprintf('\n=== ͳ�ƽ��  %d������) ===\n', n_runs);
    fprintf('�㷨\t\t��ֵ (AVG)\t\t��׼�� (STD)\n');
    for j = 1:numAlgos
        fprintf('%-6s\t%.4e\t\t%.4e\n', algorithms{j}, summaryTable(j, 1), summaryTable(j, 2));
    end

    %% ����ÿ���㷨��ƽ����������
    avg_convergence = zeros(numAlgos, Max_iter);
    for j = 1:numAlgos
        valid_curves = all_convergence{j}(~any(isnan(all_convergence{j}), 2), :);
        if isempty(valid_curves)
            avg_convergence(j, :) = NaN;
        else
            avg_convergence(j, :) = mean(valid_curves, 1);
        end
    end

       %% ���������㷨��ƽ���������ߣ�ͬһͼ�У�
    figure('Units', 'normalized', 'OuterPosition', [0 0 0.6 0.6], 'Color', 'w'); % ��Ϊ�����α���
    hold on;
    grid on;
    set(gca, 'YScale', 'log'); % ����������ʾ
    for j = 1:numAlgos
        semilogy(1:Max_iter, avg_convergence(j, :), ...
            'Color', algorithm_colors(j, :), ...
            'LineWidth', 3, ...            % ���߼Ӵ�
            'DisplayName', algorithms{j});
    end
    axis square; % ����������
    title(sprintf('ƽ���������� (%d������)', n_runs), 'FontSize', 14, 'FontWeight', 'bold');
    xlabel('��������', 'FontSize', 12);
    ylabel('������Ӧ��ֵ', 'FontSize', 12);
    legend('Location', 'eastoutside', 'FontSize', 9, 'NumColumns', 2);
    xlim([1, Max_iter]);

    
    %% ���������ļ�
    save('optimization_stats.mat', 'final_fitness', 'summaryTable', 'avg_convergence', 'algorithms');
    fprintf('ͳ�ƽ���ѱ��浽 optimization_stats.mat.\n');
    
    %% ��ʾԭʼͼ�񲿷֣��������䣩
    try
        img = imread('result_image.png');
        figure;
        imshow(img);
        title('Result Image');
    catch ME
        warning('�޷�����ͼ���ļ���%s', ME.message);
    end
end
