import scipy.io as sio
import numpy as np

data = sio.loadmat('results_UAV_strict.mat')
scores = data['Best_Scores'].flatten()
print("Best Scores:", scores)
print("Min Score:", np.min(scores))
print("Max Score:", np.max(scores))
print("Mean Score:", np.mean(scores))
print("Std Dev:", np.std(scores))
print("Median Score:", np.median(scores))

