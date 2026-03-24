function [bestScore, bestPos, convCurve] = AMS_AOO_Modified(pop_size, Max_iter, lb, ub, dim, fobj)
% AMS_AOO_Modified —— 改进后的动麦优化算法 (AOO)
%
% 主要改进思路：
%   1. 对立学习（Opposition-Based Learning, OBL）初始化：提升初始种群质量，使得前期目标值不至于过高。
%   2. 分段策略：
%       - 迭代 1 ~ T0（约 60%）：以增强全局搜索（Lévy 飞行 + 差分扰动）为主，并偶尔调用原 AOO 探索分支。
%       - 迭代 T0+1 ~ Max_iter：回归“原 AOO”的探索/开发混合模型，逐渐弱化 Lévy 等大步扰动，专注局部收敛。
%   3. 动态参数设计：早期保留较大扰动系数，后期收敛时逐步衰减它们，并使用原 AOO 定义的 c=(1 - t/Max_iter)^3 以控制探索-开发平衡。
%   4. 每次更新后进行边界检查：强制将解截断到 [lb, ub] 区间。
%
% 输入参数：
%   pop_size   — 种群规模
%   Max_iter   — 最大迭代次数
%   lb, ub     — 上下界，可以是标量或长度为 dim 的向量
%   dim        — 问题维度
%   fobj       — 目标函数句柄，fobj(x) 返回 1×1 实数
%
% 输出参数：
%   bestScore  — 全局最优目标值
%   bestPos    — 全局最优解向量 (1×dim)
%   convCurve  — 收敛曲线 (1×Max_iter)，记录每代最优值

    % --------------- 1. 上下界处理 ---------------
    if isscalar(lb)
        lb = repmat(lb, 1, dim);
    end
    if isscalar(ub)
        ub = repmat(ub, 1, dim);
    end

    % --------------- 2. OBL 初始化 ----------------
    % 2.1 随机初始化
    X = rand(pop_size, dim) .* (ub - lb) + lb;   % 纯随机
    % 2.2 计算对立解
    X_opp = repmat(lb, pop_size, 1) + repmat(ub - lb, pop_size, 1) - X;
    % 2.3 合并后选前 pop_size 个最优
    X_all = [X; X_opp];  % 2*pop_size × dim
    fitness_all = zeros(2*pop_size, 1);
    for k = 1 : 2*pop_size
        fitness_all(k) = fobj(X_all(k,:));
    end
    [~, idx_sort] = sort(fitness_all);
    X = X_all(idx_sort(1:pop_size), :);
    fitness = fitness_all(idx_sort(1:pop_size));
    [bestScore, idx_best] = min(fitness);
    bestPos = X(idx_best, :);

    % --------------- 3. 预分配并设置常用参数 ----------------
    convCurve = zeros(1, Max_iter);
    T0 = floor(0.6 * Max_iter);         % 60% 迭代作为分段分界
    beta_levy_initial = 1.5;             % Lévy 分布的 β
    F_de_initial    = 0.7;               % 差分扰动的缩放因子，后期会衰减为 0
    alpha_levy_initial = 0.9;            % Lévy 步长因子（可动态衰减）
    regenerate_prob = 0.05;              % 早期可适当设置稍高，后期不使用甚至设为 0

    % 为后期原 AOO 计算做准备：x_i 参数初始化（用于弹射 J）
    % 在原文中 x = 3 * rand(1, pop_size) / dim;
    % 我们用当前种群 X(i,:) 的向量范数平方/ dim 来近似 x(i)^2
    % 同时，原 AOO 还需要 m、L、e 等参数，我们在后面分块中再计算

    % --------------- 4. 主循环迭代 ----------------
    for t = 1 : Max_iter
        c = (1 - t/Max_iter)^3;    % 原 AOO 中的“动态因子”
        
        % 根据迭代阶段动态调整 Lévy 步长因子和 DE 缩放因子
        if t <= T0
            % 早期：保持较大扰动
            beta_levy = beta_levy_initial * (1 - t/T0);    
            F_de    = F_de_initial * (1 - t/T0);
            alpha_levy = alpha_levy_initial * (1 - t/T0);
        else
            % 后期：衰减到 0，回归原 AOO 精细开发
            beta_levy = 0;   
            F_de      = 0;
            alpha_levy = 0;
        end
        
        % 提前生成好 Lévy 飞行步长 (仅在 beta_levy>0 时有意义)
        if beta_levy > 0
            P = levy(pop_size, dim, beta_levy);  
            % P 大体分布重尾，能提供大步长跳跃
        else
            P = zeros(pop_size, dim);
        end
        
        % 早期还可随机再生，后期则禁用
        if t <= T0
            regen_prob = regenerate_prob;
        else
            regen_prob = 0;
        end
        
        % ---------- 4.1：根据当前阶段进行逐个个体更新 ----------
        for i = 1 : pop_size
            % ---------- 4.1.1：如果是“早期阶段”(t<=T0)，优先增强探索) ----------
            if t <= T0
                r1 = rand;
                if r1 < 0.5 && beta_levy > 0
                    % （增强探索）Lévy 飞行式跳跃
                    % X_new = bestPos + alpha_levy * P(i,:) .* bestPos
                    X_new = bestPos + alpha_levy * P(i,:) .* bestPos;
                elseif r1 < 0.8 && F_de > 0
                    % （增强探索）差分扰动
                    ids = randperm(pop_size, 2);
                    X_new = bestPos + F_de * ( X(ids(1), :) - X(ids(2), :) );
                else
                    % （兼顾原 AOO 探索分支）
                    W = c/pi * (2 * rand(1, dim) - 1) .* ub;
                    if mod(i, pop_size/10) == 0
                        X_new = mean(X,1) + W;
                    elseif mod(i, pop_size/10) == 1
                        X_new = bestPos + W;
                    else
                        X_new = X(i, :) + W;
                    end
                end
                
            % ---------- 4.1.2：如果是“后期阶段”(t>T0)，回归原 AOO 的探索/开发) ----------
            else
                if rand > 0.5
                    % 原 AOO 中“探索”分支（滚动 W 更新）
                    W = c/pi * (2 * rand(1, dim) - 1) .* ub;
                    if mod(i, pop_size/10) == 0
                        X_new = mean(X,1) + W;
                    elseif mod(i, pop_size/10) == 1
                        X_new = bestPos + W;
                    else
                        X_new = X(i, :) + W;
                    end
                else
                    if rand > 0.5
                        % 原 AOO 中“开发”分支1：（hygroscopic 滚动 R 更新）
                        % 计算 m、L、e 参数
                        m_i = 0.5 * rand / dim;
                        L_i = pop_size / dim * rand;
                        e_i = m_i;
                        A = ub - abs( ub * t * sin(2*pi*rand) / Max_iter );
                        % 向量化计算 R，其中 unifrnd(-A, A)
                        R = ( (m_i * e_i + L_i^2) / dim ) .* ( -A + (2.*A) .* rand(1, dim) );
                        X_new = bestPos + R + c * P(i,:).* bestPos;
                    else
                        % 原 AOO 中“开发”分支2：（弹射 J 更新）
                        m_i = 0.5 * rand / dim;
                        L_i = pop_size / dim * rand;  % L_i未用，可省略
                        e_i = m_i;                    % e_i未用，可省略
                        % 弹射参数
                        k = 0.5 + 0.5 * rand;
                        B = ub - abs( ub * t * cos(2*pi*rand) / Max_iter );
                        % 用当前 X(i,:) 的范数平方/ dim 近似原 AOO 中 x(i)^2
                        xi_sq = sum( X(i,:).^2 ) / dim;
                        theta = pi * rand;
                        alpha_e = 1/pi * exp( (randi([0, t]) / Max_iter) );
                        g = 9.8 / dim;
                        % J = 2*k*x(i)^2*sin(2θ)/(m(i)*g) * (1-α) / dim  * unifrnd(-B,B,1,dim)
                        J = ( 2 * k * xi_sq * sin(2*theta) ) / (m_i * g) * (1 - alpha_e) / dim ...
                            .* ( -B + (2.*B) .* rand(1, dim) );
                        X_new = bestPos + J + c * P(i,:).* bestPos;
                    end
                end
            end
            
            % ---------- 4.1.3：随机再生(跳出局部陷阱) ----------
            if rand < regen_prob
                % 重采样一个随机解
                X_new = lb + rand(1, dim).*(ub - lb);
            end
            
            % ---------- 4.1.4：边界检查 ----------
            X_new = max( min(X_new, ub), lb );
            
            % ---------- 4.1.5：贪婪选择/更新 ----------
            f_new = fobj(X_new);
            if f_new < fitness(i)
                X(i,:) = X_new;
                fitness(i) = f_new;
                % 若更优则更新全局最优
                if f_new < bestScore
                    bestScore = f_new;
                    bestPos = X_new;
                end
            end
        end
        
        % 记录收敛曲线
        convCurve(t) = bestScore;
    end
end


% ======================= Lévy 飞行函数 =======================
function Z = levy(n, m, beta)
%  输入 n, m：分别是所需 Lévy 步长矩阵的行数和列数
%      beta：Lévy 分布的重尾参数 (通常取 1.5)
%  输出 Z：维度为 (n×m) 的 Lévy 步长矩阵
    num = gamma(1 + beta) * sin(pi * beta / 2);
    den = gamma((1 + beta)/2) * beta * 2^((beta - 1)/2);
    sigma_u = (num/den)^(1/beta);
    u = sigma_u .* randn(n, m);
    v = randn(n, m);
    Z = u ./ ( abs(v).^(1/beta) );
end
