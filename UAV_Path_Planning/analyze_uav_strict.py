import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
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

def load_uav_results(mat_file):
    if not os.path.exists(mat_file):
        print(f"Error: File {mat_file} not found. Please run flyMountain_DAOA.m first.")
        return None
    
    data = sio.loadmat(mat_file)
    # Check if struct is nested
    if 'Results_UAV' in data:
        results = data['Results_UAV']
        # Extract fields from struct (0,0) because loadmat returns 2D array for structs
        best_scores = results['Best_Scores'][0,0].flatten()
        convergence = results['Convergence_Curves'][0,0]
        delays = results['All_Best_Delays'][0,0]
        return best_scores, convergence, delays
    else:
        print("Error: 'Results_UAV' struct not found in .mat file.")
        return None

def plot_convergence(convergence_data, save_path='uav_convergence_strict.png'):
    plt.figure(figsize=(10, 6))
    
    # Calculate mean and std
    mean_curve = np.mean(convergence_data, axis=0)
    std_curve = np.std(convergence_data, axis=0)
    iterations = np.arange(1, len(mean_curve) + 1)
    
    # Plot mean
    plt.plot(iterations, mean_curve, 'b-', linewidth=2, label='DAOA (Mean)')
    
    # Plot confidence interval (Mean +/- Std)
    plt.fill_between(iterations, mean_curve - std_curve, mean_curve + std_curve, 
                     color='b', alpha=0.2, label='Standard Deviation')
    
    plt.xlabel('Iteration')
    plt.ylabel('Cost Function (Path Length + Penalty)')
    plt.title('UAV Path Planning Convergence (30 Independent Runs)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved convergence plot to {save_path}")

def plot_boxplot(scores, save_path='uav_boxplot_strict.png'):
    plt.figure(figsize=(6, 6))
    
    # Create DataFrame for Seaborn
    df = pd.DataFrame({'Cost': scores, 'Algorithm': ['DAOA'] * len(scores)})
    
    sns.boxplot(x='Algorithm', y='Cost', data=df, width=0.5, palette="Set2")
    sns.stripplot(x='Algorithm', y='Cost', data=df, color='black', alpha=0.5, jitter=True)
    
    plt.ylabel('Best Cost Function Value')
    plt.title('Statistical Stability of DAOA (30 Runs)')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved boxplot to {save_path}")

if __name__ == "__main__":
    mat_file = r"e:\postgraduate\first year\DAOA\IHBA_mountain-master\IHBA_mountain-master\results_UAV_strict.mat"
    
    print("Analyzing UAV Strict Results...")
    results = load_uav_results(mat_file)
    
    if results:
        scores, convergence, delays = results
        
        print(f"Loaded {len(scores)} runs.")
        print(f"Best Score: {np.min(scores):.4f}")
        print(f"Mean Score: {np.mean(scores):.4f}")
        print(f"Std Dev:    {np.std(scores):.4f}")
        
        plot_convergence(convergence)
        plot_boxplot(scores)
        
        # Save summary statistics
        with open('uav_strict_stats.txt', 'w') as f:
            f.write(f"Mean: {np.mean(scores):.4f}\n")
            f.write(f"Std: {np.std(scores):.4f}\n")
            f.write(f"Best: {np.min(scores):.4f}\n")
            f.write(f"Worst: {np.max(scores):.4f}\n")
