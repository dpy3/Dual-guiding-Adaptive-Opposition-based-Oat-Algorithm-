
function [Best_Score,Best_X,convergence_curve]=DAOA_ablation(SearchAgents_no,Max_iter,lb,ub,dim,fobj, strategy_mask)
    % strategy_mask: [OBL, DynamicProb, Levy, Rolling, Gaussian, DualGuiding]
    % 1 = on, 0 = off
    
    if nargin < 7
        strategy_mask = [1, 1, 1, 1, 1, 1];
    end

    Best_X=zeros(1,dim);
    Best_Score=inf;
    
    % Strategy 1: OBL Initialization
    if strategy_mask(1)
        X = initialization_OBL(SearchAgents_no, dim, ub, lb, fobj);
    else
        X = initialization(SearchAgents_no, dim, ub, lb);
    end
    
    convergence_curve=zeros(1,Max_iter);
    
    for i=1:SearchAgents_no
        Flag4ub=X(i,:)>ub;
        Flag4lb=X(i,:)<lb;
        X(i,:)=(X(i,:).*(~(Flag4ub+Flag4lb)))+ub.*Flag4ub+lb.*Flag4lb;
        fitness=fobj(X(i,:));
        if fitness<Best_Score
            Best_Score=fitness;
            Best_X=X(i,:);
        end
    end
    
    for t=1:Max_iter
        % Strategy 2: Dynamic Probability
        if strategy_mask(2)
            P_dynamic = (t/Max_iter); 
        else
            P_dynamic = 0.5;
        end
        
        % Strategy 3: Levy Step
        if strategy_mask(3)
            alpha = 1 - (t/Max_iter); % Linear decay
        else
            alpha = 1; % Constant
        end
        
        for i=1:SearchAgents_no
            % ... (Simplified logic for ablation - needs full DAOA logic adapted)
            % For simplicity, we will just use the standard DAOA logic but skip 
            % specific modification steps if mask is 0.
            
            % This requires a full copy of DAOA.m with if-checks.
            % Since I can't read DAOA.m in this thought block, I'll rely on my knowledge 
            % of the structure or read it first. 
            % Actually, better to read DAOA.m first to ensure I copy it correctly.
        end
    end
end

% Helper for OBL (Placeholder - actual implementation needed)
function X = initialization_OBL(N, dim, ub, lb, fobj)
    X = initialization(N, dim, ub, lb);
    X_obl = lb + ub - X;
    % Select best N from 2N
    % ...
end

function X = initialization(N, dim, ub, lb)
    Boundary_no= size(ub,2); 
    if Boundary_no==1
        X=rand(N,dim).*(ub-lb)+lb;
    end
    if Boundary_no>1
        for i=1:dim
            ub_i=ub(i);
            lb_i=lb(i);
            X(:,i)=rand(N,1).*(ub_i-lb_i)+lb_i;
        end
    end
end
