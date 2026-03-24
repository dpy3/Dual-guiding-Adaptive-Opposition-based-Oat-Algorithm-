
import scipy.io as sio
import os

try:
    path = r'e:\postgraduate\first year\DAOA\IHBA_mountain-master\IHBA_mountain-master\results_UAV_strict.mat'
    if not os.path.exists(path):
        print(f"File not found: {path}")
    else:
        data = sio.loadmat(path)
        print("Keys:", data.keys())
        if 'Comparison_Data' in data:
             print("Comparison Data found!")
        
except Exception as e:
    print(f"Error: {e}")
