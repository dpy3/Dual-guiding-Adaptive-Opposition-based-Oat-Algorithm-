function error = wsn_fitness(x, anchors, est_dists)
% WSN_FITNESS Objective function for node localization
% Inputs:
%   x: [1x2] coordinates (x, y) to evaluate
%   anchors: [Nx2] coordinates of anchor nodes
%   est_dists: [Nx1] estimated distances from unknown node to anchors
% Output:
%   error: Sum of absolute differences between calculated and estimated distances

    num_anchors = size(anchors, 1);
    error = 0;
    
    for i = 1:num_anchors
        d_calc = sqrt((x(1) - anchors(i,1))^2 + (x(2) - anchors(i,2))^2);
        d_est = est_dists(i);
        % error = error + abs(d_calc - d_est); % L1 norm
        error = error + (d_calc - d_est)^2;  % L2 norm (Mean Square Error approach) usually converges better
    end
    
    error = sqrt(error / num_anchors); % RMSE-like
end
