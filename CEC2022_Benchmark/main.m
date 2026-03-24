%% Main script for comparing multiple algorithms
clear; clc; close all;

%% Parameter settings
SearchAgents   = 30;                % population size
Max_iterations = 3;              % maximum number of iterations
number         = 'F22';             % test function: F1~F23
[lb,ub,dim,fobj] = Get_Functions_details(number);

%% Run all algorithms
[GOOSE_score,   GOOSE_pos,   GOOSE_curve]    = GOOSE(SearchAgents,Max_iterations,lb,ub,dim,fobj);
[AOO_score,     AOO_pos,     AOO_curve]      = AOO(SearchAgents,Max_iterations,lb,ub,dim,fobj);
[AMS_AOO_score, AMS_AOO_pos, AMS_AOO_curve]  = AMS_AOO(SearchAgents,Max_iterations,lb,ub,dim,fobj);

%[BKA_score, BKA_pos, BKA_curve]   = BKA(SearchAgents,Max_iterations,lb,ub,dim,fobj);
%[WOA_score, WOA_pos, WOA_curve]   = WOA(SearchAgents,Max_iterations,lb,ub,dim,fobj);
[SCA_score, SCA_pos, SCA_curve]   = SCA(SearchAgents,Max_iterations,lb,ub,dim,fobj);
%[FOX_score, FOX_pos, FOX_curve]   = FOX(SearchAgents,Max_iterations,lb,ub,dim,fobj);
[ALO_score, ALO_pos, ALO_curve]   = ALO(SearchAgents,Max_iterations,lb,ub,dim,fobj);
[BA_score,  BA_pos,  BA_curve]    = BA(SearchAgents,Max_iterations,lb,ub,dim,fobj);
[GSA_score, GSA_pos, GSA_curve]   = GSA(SearchAgents,Max_iterations,lb,ub,dim,fobj);
%[HHO_score, HHO_pos, HHO_curve]   = HHO(SearchAgents,Max_iterations,lb,ub,dim,fobj);
[MFO_score, MFO_pos, MFO_curve]   = MFO(SearchAgents,Max_iterations,lb,ub,dim,fobj);

%% Visualization
figure('Color',[1 1 1]);

% 3D surface of the test function
subplot(1,2,1);
func_plot(number);
title(number);
xlabel('x'); ylabel('y'); zlabel('z');

% Convergence curves
subplot(1,2,2);
CNT   = 25;
idxs  = round(linspace(1,Max_iterations,CNT));
iters = 1:Max_iterations;

useLog = ~ismember(number, {'F16','F9','F11'});
hold on;

% Safe plotting for each algorithm
safePlot(GOOSE_curve,   'b-*');
safePlot(AOO_curve,     'r-p');
safePlot(AMS_AOO_curve, 'g-o');
%safePlot(BKA_curve,     'm-s');
%safePlot(WOA_curve,     'c-d');
safePlot(SCA_curve,     'k-^');
%safePlot(FOX_curve,     'y-v');
safePlot(ALO_curve,     '<','Color',[0.8,0.3,0.3]);
safePlot(BA_curve,      'p','Color',[0.3,0.3,0.8]);
safePlot(GSA_curve,     'x','Color',[0.6,0.1,0.6]);
%safePlot(HHO_curve,     'o','Color',[0.1,0.6,0.6]);
safePlot(MFO_curve,     '*','Color',[0.6,0.6,0.1]);

grid on;
title('Convergence Curves',number);
xlabel('Iteration');
ylabel('Fitness Value');
legend( ...
    'GOOSE','AOO','AMS\_AOO', ...
    'SCA','ALO','BA','GSA','MFO', ...
    'Location','eastoutside' ...
);
set(gcf,'Position',[300,300,900,400]);
hold off;

%% --- local function for safe plotting ---
function safePlot(curve, marker, varargin)
    % Ensure curve is a row vector of length Max_iterations
    curve = curve(:)';  % force row
    MaxI = evalin('base','Max_iterations');
    idxs = evalin('base','idxs');
    iters = evalin('base','iters');
    useLog = evalin('base','useLog');
    
    if numel(curve)==MaxI
        if useLog
            semilogy(iters(idxs), curve(idxs), marker, varargin{:}, 'LineWidth',1);
        else
            plot(iters(idxs), curve(idxs), marker, varargin{:}, 'LineWidth',1);
        end
    end
end
