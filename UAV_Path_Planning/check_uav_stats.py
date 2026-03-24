
import scipy.io as sio
import numpy as np

try:
    mat_path = r'e:\postgraduate\first year\DAOA\IHBA_mountain-master\IHBA_mountain-master\results_UAV_strict.mat'
    data = sio.loadmat(mat_path)
    
    best_scores = data['Best_Scores'].flatten()
    
    mean_score = np.mean(best_scores)
    std_score = np.std(best_scores)
    
    print(f"Mean Best Score: {mean_score:.2f}")
    print(f"Std Dev Score: {std_score:.2f}")
    
except Exception as e:
    print(f"Error: {e}")
