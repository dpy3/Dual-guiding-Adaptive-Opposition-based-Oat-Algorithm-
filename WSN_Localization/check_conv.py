import scipy.io as sio
import numpy as np

mat_file = r"e:\postgraduate\first year\DAOA\Engineering applications and UAV\results_WSN_strict.mat"
data = sio.loadmat(mat_file)
conv = data['Results_WSN']['Convergence_Curves'][0,0]

print(f"Shape: {conv.shape}")
print(f"Row 0 sum: {np.sum(conv[0,:])}")
print(f"Row 1 sum: {np.sum(conv[1,:])}")
print(f"Row 29 sum: {np.sum(conv[29,:])}")
