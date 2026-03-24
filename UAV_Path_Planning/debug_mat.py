import scipy.io as sio
import numpy as np

data = sio.loadmat('results_UAV_strict.mat')
print("Keys:", data.keys())
print("UAV_Paths shape:", data['UAV_Paths'].shape)
print("UAV_Paths dtype:", data['UAV_Paths'].dtype)
print("UAV_Paths[0] shape:", data['UAV_Paths'][0].shape)
print("Type of first element:", type(data['UAV_Paths'][0,0]))
print("First element:", data['UAV_Paths'][0,0])
print("First element shape:", data['UAV_Paths'][0,0].shape)
