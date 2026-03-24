import scipy.io as sio
import numpy as np
import os

mat_file = r"e:\postgraduate\first year\DAOA\Engineering applications and UAV\results_WSN_strict.mat"

if not os.path.exists(mat_file):
    print("File not found.")
else:
    try:
        data = sio.loadmat(mat_file)
        print("Keys:", data.keys())
        
        if 'Results_WSN' in data:
            results = data['Results_WSN']
            print("Results_WSN structure:", results.dtype.names)
            
            ale_history = results['ALE_History'][0,0]
            print(f"ALE History shape: {ale_history.shape}")
            print(f"ALE History (first 5): {ale_history.flatten()[:5]}")
            print(f"Mean ALE: {np.mean(ale_history)}")
            
            if 'All_Estimated_Nodes' in results.dtype.names:
                est_nodes = results['All_Estimated_Nodes'][0,0]
                print(f"All_Estimated_Nodes shape: {est_nodes.shape}")
                # Check first element
                first_run_nodes = est_nodes[0,0]
                print(f"First run nodes shape: {first_run_nodes.shape}")
            else:
                print("All_Estimated_Nodes not found.")
                
            if 'Convergence_Curves' in results.dtype.names:
                conv = results['Convergence_Curves'][0,0]
                print(f"Convergence_Curves shape: {conv.shape}")
                # Check first curve
                if conv.shape[0] > 0:
                    print(f"First curve (first 5): {conv[0, :5]}")
            else:
                print("Convergence_Curves not found.")
        else:
            print("Results_WSN not found.")
            
    except Exception as e:
        print(f"Error loading: {e}")
