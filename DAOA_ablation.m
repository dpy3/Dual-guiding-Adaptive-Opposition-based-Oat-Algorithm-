
function [Best_Score,Best_X,convergence_curve] = DAOA_ablation(pop_size, iter_max, lb, ub, dim, fhd, strategies)
    % strategies: struct with fields 'OBL', 'Gaussian', 'DynamicProb', 'DualGuiding'
    % Default: all true
    
    if nargin < 7
        strategies = struct('OBL', true, 'Gaussian', true, 'DynamicProb', true, 'DualGuiding', true);
    end

    %%—— 参数检查 ——%%
    if isscalar(lb)
        lb = repmat(lb, 1, dim);
    end
    if isscalar(ub)
        ub = repmat(ub, 1, dim);
    end

    %%—— 初始化 ——%%
    % Strategy 1: OBL Initialization
    X = initialization(pop_size, dim, ub, lb);
    
    if strategies.OBL
        X_opp = zeros(pop_size, dim);
        for i = 1:pop_size
            X_opp(i,:) = lb + ub - X(i,:);
        end
        Pop = zeros(pop_size, dim);
        Pop_Fit = zeros(1, pop_size);
        for i = 1:pop_size
            f1 = feval(fhd, X(i,:));
            f2 = feval(fhd, X_opp(i,:));
            if f1 <= f2
                Pop(i,:) = X(i,:);
                Pop_Fit(i) = f1;
            else
                Pop(i,:) = X_opp(i,:);
                Pop_Fit(i) = f2;
            end
        end
    else
        % Standard Initialization
        Pop = X;
        Pop_Fit = zeros(1, pop_size);
        for i = 1:pop_size
            Pop_Fit(i) = feval(fhd, Pop(i,:));
        end
    end

    % 全局最优初始化
    [Best_Score, idx0] = min(Pop_Fit);
    Best_X = Pop(idx0,:);

    convergence_curve = inf(1, iter_max);
    convergence_curve(1) = Best_Score;

    %%—— 其他参数初始化 ——%%
    x = 3 * rand(1, pop_size) / dim;
    m = 0.5 * rand(1, pop_size) / dim;
    L = (pop_size / dim) * rand(1, pop_size);
    e = m;
    g = 9.8 / dim;
    beta_levy = 1.5;

    %%—— 迭代过程 ——%%
    for t = 1:iter_max
        c = (1 - t/iter_max)^2;    
        P = levy(pop_size, dim, beta_levy);

        % Strategy 2: Dynamic Probability
        if strategies.DynamicProb
            exploit_prob = 0.3 + 0.4*(t/iter_max);
        else
            exploit_prob = 0.5; % Fixed probability
        end

        for i = 1:pop_size
            r1 = rand();
            if r1 < exploit_prob
                %% —— 开发阶段 —— %%
                if rand() > 0.5
                    % 滚动
                    A = ub - abs(ub .* (t/iter_max) .* sin(2*pi*rand()) );
                    R = ((m(i)*e(i) + L(i)^2) / dim) .* ( -A + (2.*A) .* rand(1, dim) );
                    X_new = Best_X + R + c * P(i,:) .* Best_X;
                else
                    % 弹射
                    k = 0.5 + 0.5*rand();
                    B = ub - abs(ub .* (t/iter_max) .* cos(2*pi*rand()));
                    alpha_e = (1/pi) * exp(randi([0,t])/iter_max);
                    theta = pi * rand();
                    J = (2 * k * x(i)^2 * sin(2*theta) / (m(i)*g)) ...
                       * ((1 - alpha_e)/dim) .* ( -B + (2.*B) .* rand(1, dim) );
                    X_new = Best_X + J + c * P(i,:) .* Best_X;
                end

                % Strategy 3: Gaussian Perturbation (part of exploitation enhancement)
                if strategies.Gaussian
                    if mod(t, ceil(iter_max*0.1)) == 0
                        gauss_step = 0.01 * (ub - lb);
                        X_gauss = Best_X + gauss_step .* randn(1, dim);
                        X_gauss = max(min(X_gauss, ub), lb);
                        f_tmp = feval(fhd, X_gauss);
                        if f_tmp < Best_Score
                            Best_Score = f_tmp;
                            Best_X = X_gauss; % Note: Logic in original was slightly different (updated Best_X but not Pop directly here)
                        end
                    end
                end

            else
                %% —— 探索阶段 —— %%
                W = (c/pi) * (2*rand(1,dim) - 1) .* ub * (1 - t/iter_max);
                
                % Strategy 4: Dual Guiding
                if strategies.DualGuiding
                    if mod(i, round(pop_size/10)) == 0
                        X_new = mean(Pop, 1) + W;
                    elseif mod(i, round(pop_size/10)) == 1
                        X_new = Best_X + W;
                    else
                        X_new = Pop(i,:) + W;
                    end
                else
                    % Standard AOO exploration
                    X_new = Pop(i,:) + W; 
                end
            end

            % 边界检查
            X_new = boundaryCheck(X_new, lb, ub);

            % 评估新解
            f_new = feval(fhd, X_new);
            if f_new < Pop_Fit(i)
                Pop(i,:) = X_new;
                Pop_Fit(i) = f_new;
            end

            if Pop_Fit(i) < Best_Score
                Best_Score = Pop_Fit(i);
                Best_X = Pop(i,:);
            end
        end
        convergence_curve(t) = Best_Score;
    end
end

function x = boundaryCheck(x, lb, ub)
    x = max(min(x, ub), lb);
end

function X = initialization(N, dim, ub, lb)
    Boundary_no = numel(ub);
    if Boundary_no == 1
        X = rand(N, dim) .* (ub - lb) + lb;
    else
        X = zeros(N, dim);
        for j = 1:dim
            X(:, j) = rand(N, 1) .* (ub(j) - lb(j)) + lb(j);
        end
    end
end

function z = levy(n, m, beta)
    num = gamma(1+beta)*sin(pi*beta/2);
    den = gamma((1+beta)/2)*beta*2^((beta-1)/2);
    sigma_u = (num/den)^(1/beta);
    u = sigma_u .* randn(n, m);
    v = randn(n, m);
    z = u ./ (abs(v).^(1/beta));
end
