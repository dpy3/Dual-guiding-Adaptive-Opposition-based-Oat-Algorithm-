import scipy.io as sio
import numpy as np
import os

mat_file = r"e:\postgraduate\first year\DAOA\IHBA_mountain-master\IHBA_mountain-master\results_UAV_strict.mat"

if not os.path.exists(mat_file):
    print(f"Error: File not found: {mat_file}")
    exit(1)

try:
    data = sio.loadmat(mat_file)
    # Check structure. Usually it might be under 'Results_UAV' or just variables.
    print(f"Keys: {data.keys()}")
    
    if 'Best_Scores' in data:
        scores = data['Best_Scores'].flatten()
        print(f"Mean Fitness: {np.mean(scores):.4f}")
        print(f"Std Dev: {np.std(scores):.4f}")
        print(f"Best: {np.min(scores):.4f}")
        print(f"Worst: {np.max(scores):.4f}")
        print(f"Median: {np.median(scores):.4f}")
    elif 'Results_UAV' in data:
        res = data['Results_UAV']
        # Depending on how it was saved, it might be a struct.
        # Let's assume it has 'Best_Score' or similar.
        # We need to inspect the fields.
        print(f"Results_UAV dtype: {res.dtype}")
        
        # Try to extract Best_Score (array of 30 values)
        if 'Best_Score' in res.dtype.names:
            best_scores = res['Best_Score'][0,0]
            print(f"Best_Score shape: {best_scores.shape}")
            
            # Flatten if necessary
            scores = best_scores.flatten()
            
            print(f"Mean Fitness: {np.mean(scores):.4f}")
            print(f"Std Dev: {np.std(scores):.4f}")
            print(f"Best: {np.min(scores):.4f}")
            print(f"Worst: {np.max(scores):.4f}")
            print(f"Median: {np.median(scores):.4f}")
            
        else:
            print("Best_Score not found in Results_UAV")
            
    else:
        # Maybe variables are top level?
        if 'Best_Score' in data:
             scores = data['Best_Score'].flatten()
             print(f"Mean Fitness: {np.mean(scores):.4f}")
             print(f"Std Dev: {np.std(scores):.4f}")
        else:
             print("Results_UAV or Best_Score not found")

except Exception as e:
    print(f"Exception: {e}")
