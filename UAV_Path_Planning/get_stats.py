import scipy.io as sio
import numpy as np

data = sio.loadmat('results_UAV_strict.mat')
best_scores = data['Best_Scores'].flatten()
print(f"Mean: {np.mean(best_scores):.4f}")
print(f"Std: {np.std(best_scores):.4f}")
print(f"Best: {np.min(best_scores):.4f}")
print(f"Worst: {np.max(best_scores):.4f}")
print(f"Median: {np.median(best_scores):.4f}")
