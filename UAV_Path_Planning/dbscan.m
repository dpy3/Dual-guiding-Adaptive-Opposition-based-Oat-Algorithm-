function IDX = dbscan(X, epsilon, MinPts)
% DBSCAN Clustering Algorithm (Simple Implementation for compatibility)
% X: Data matrix (n x p)
% epsilon: Neighborhood radius
% MinPts: Minimum points in neighborhood
% IDX: Cluster labels (0 for unvisited, -1 for noise, 1..k for clusters)

    C = 0;
    n = size(X, 1);
    IDX = zeros(n, 1);
    
    % Calculate distance matrix
    % If pdist2 is not available, manual calculation:
    % D = sqrt(bsxfun(@plus, dot(X,X,2), dot(X,X,2)') - 2*(X*X'));
    try
        D = pdist2(X, X);
    catch
        D = zeros(n, n);
        for i = 1:n
            for j = 1:n
                D(i,j) = norm(X(i,:) - X(j,:));
            end
        end
    end
    
    visited = false(n, 1);
    
    for i = 1:n
        if ~visited(i)
            visited(i) = true;
            Neighbors = find(D(i, :) <= epsilon);
            
            if numel(Neighbors) < MinPts
                IDX(i) = -1; % Noise
            else
                C = C + 1;
                IDX(i) = C;
                
                % Expand cluster
                k = 1;
                while k <= numel(Neighbors)
                    j = Neighbors(k);
                    
                    if ~visited(j)
                        visited(j) = true;
                        Neighbors2 = find(D(j, :) <= epsilon);
                        if numel(Neighbors2) >= MinPts
                            Neighbors = [Neighbors, Neighbors2];
                        end
                    end
                    
                    if IDX(j) == 0
                        IDX(j) = C;
                    end
                    
                    k = k + 1;
                end
            end
        end
    end
end
