import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# Set style for publication quality
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.dpi'] = 300

def load_wsn_results(mat_file):
    if not os.path.exists(mat_file):
        print(f"Error: File {mat_file} not found. Please run main_WSN_DAOA.m first.")
        return None
    
    try:
        data = sio.loadmat(mat_file)
        if 'Results_WSN' in data:
            results = data['Results_WSN']
            # Access fields from 1x1 struct
            ale_history = results['ALE_History'][0,0].flatten()
            
            # Check if Convergence_Curves exists and has data
            if 'Convergence_Curves' in results.dtype.names:
                convergence = results['Convergence_Curves'][0,0]
            else:
                convergence = None

            # Check for All_Estimated_Nodes
            if 'All_Estimated_Nodes' in results.dtype.names:
                # This might be a cell array or a 3D array depending on how it was saved
                # In strict mode, we expect (NumRuns, NumNodes, 2) or (NumRuns, 1) cell array
                est_nodes_raw = results['All_Estimated_Nodes'][0,0]
                
                if est_nodes_raw.ndim == 3:
                     # (NumRuns, NumNodes, 2)
                     est_nodes = est_nodes_raw
                elif est_nodes_raw.ndim == 1 or (est_nodes_raw.ndim == 2 and est_nodes_raw.shape[1] == 1):
                     # Cell array of arrays
                     # Convert to 3D array if possible
                     num_runs = est_nodes_raw.shape[0]
                     # Assume first element shape is correct
                     first_elem = est_nodes_raw[0] if est_nodes_raw.ndim==1 else est_nodes_raw[0,0]
                     if isinstance(first_elem, np.ndarray):
                         num_nodes, dim = first_elem.shape
                         est_nodes = np.zeros((num_runs, num_nodes, dim))
                         for i in range(num_runs):
                             elem = est_nodes_raw[i] if est_nodes_raw.ndim==1 else est_nodes_raw[i,0]
                             est_nodes[i] = elem
                     else:
                         est_nodes = None
                else:
                     est_nodes = None
            else:
                est_nodes = None
                
            return ale_history, convergence, est_nodes, data
        else:
            print("Error: 'Results_WSN' struct not found in .mat file.")
            return None
    except Exception as e:
        print(f"Error loading .mat file: {e}")
        return None

def plot_ale_boxplot(ale_history, save_path='WSN_Boxplot_Strict.png'):
    plt.figure(figsize=(6, 6))
    
    # Create Boxplot using matplotlib
    plt.boxplot(ale_history, vert=True, patch_artist=True, labels=['DAOA'],
                boxprops=dict(facecolor='lightblue', color='black'),
                medianprops=dict(color='red', linewidth=1.5))
    
    # Add jitter points
    y = ale_history
    x = np.random.normal(1, 0.04, size=len(y))
    plt.plot(x, y, 'k.', alpha=0.5)
    
    plt.ylabel('Average Localization Error (m)')
    plt.title('WSN Localization Error Distribution (30 Runs)')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    # Add stats annotation
    mean_val = np.mean(ale_history)
    std_val = np.std(ale_history)
    plt.text(1, np.max(ale_history), f'Mean: {mean_val:.4f}m\nStd: {std_val:.4f}m', 
             ha='center', va='bottom', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved ALE boxplot to {save_path}")

def plot_convergence_wsn(convergence_data, save_path='WSN_Convergence_Strict.png'):
    if convergence_data is None:
        return
        
    plt.figure(figsize=(10, 6))
    
    # convergence_data shape: (NumRuns, Max_Iter)
    # Filter out rows that are all zeros
    valid_mask = np.any(convergence_data != 0, axis=1)
    valid_curves = convergence_data[valid_mask]
    
    if valid_curves.shape[0] == 0:
        print("No valid convergence curves found.")
        return

    iterations = np.arange(1, valid_curves.shape[1] + 1)
    mean_curve = np.mean(valid_curves, axis=0)
    std_curve = np.std(valid_curves, axis=0)
    
    plt.plot(iterations, mean_curve, 'b-', linewidth=2, label='DAOA (Mean)')
    plt.fill_between(iterations, mean_curve - std_curve, mean_curve + std_curve, color='b', alpha=0.2, label='Std Dev')
    
    plt.xlabel('Iteration')
    plt.ylabel('Objective Function (RMSE)')
    plt.title('WSN Optimization Convergence (Node 1, 30 Runs)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved WSN convergence plot to {save_path}")

def plot_topology(mat_data, est_nodes, ale_history, save_path='WSN_Topology_Strict.png'):
    # Extract data
    if 'Anchors' not in mat_data or 'Unknowns' not in mat_data:
        print("Missing Anchor/Unknown data for topology plot.")
        return

    anchors = mat_data['Anchors']
    unknowns = mat_data['Unknowns']
    
    # Find best run index
    best_run_idx = np.argmin(ale_history)
    best_ale = ale_history[best_run_idx]
    
    if est_nodes is None:
        print("No estimated nodes data available for topology plot.")
        return
        
    best_est_nodes = est_nodes[best_run_idx]
    
    plt.figure(figsize=(10, 10))
    
    # Plot connections (Error lines) first so they are behind points
    for i in range(len(unknowns)):
        plt.plot([unknowns[i,0], best_est_nodes[i,0]], [unknowns[i,1], best_est_nodes[i,1]], 'g-', alpha=0.3, linewidth=1)

    plt.plot(anchors[:,0], anchors[:,1], 'r^', markersize=10, label='Anchors', markeredgecolor='k', zorder=3)
    plt.plot(unknowns[:,0], unknowns[:,1], 'bo', markersize=8, label='True Position', alpha=0.7, zorder=2)
    plt.plot(best_est_nodes[:,0], best_est_nodes[:,1], 'kx', markersize=8, label='Estimated (DAOA)', markeredgewidth=1.5, zorder=4)
    
    plt.legend(loc='upper right')
    plt.title(f'WSN Network Topology (Best Run, ALE={best_ale:.4f}m)')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axis('equal')
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved Topology plot to {save_path}")

if __name__ == "__main__":
    mat_file = r"e:\postgraduate\first year\DAOA\Engineering applications and UAV\results_WSN_strict.mat"
    
    print("Analyzing WSN Strict Results...")
    result = load_wsn_results(mat_file)
    
    if result:
        ale_history, convergence, est_nodes, data = result
        
        print(f"Loaded {len(ale_history)} runs.")
        print(f"Mean ALE: {np.mean(ale_history):.4f} m")
        print(f"Std ALE:  {np.std(ale_history):.4f} m")
        
        plot_ale_boxplot(ale_history)
        plot_convergence_wsn(convergence)
        plot_topology(data, est_nodes, ale_history)
        
        # Save summary
        with open('wsn_strict_stats.txt', 'w') as f:
            f.write(f"Mean ALE: {np.mean(ale_history):.4f}\n")
            f.write(f"Std ALE: {np.std(ale_history):.4f}\n")
            f.write(f"Best ALE: {np.min(ale_history):.4f}\n")
            f.write(f"Worst ALE: {np.max(ale_history):.4f}\n")
            f.write(f"Median ALE: {np.median(ale_history):.4f}\n")
