import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.io as sio
import os

# Set style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.dpi'] = 300

def replot_wsn():
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.join(base_dir, 'results_WSN_strict.mat')
    fig_dir = os.path.join(base_dir, 'figures_strict')
    
    if not os.path.exists(fig_dir):
        os.makedirs(fig_dir)
        
    print(f"Loading results from {mat_path}...")
    data = sio.loadmat(mat_path)
    
    # Extract data
    # ALE_History is (30, 1)
    ale_history = data['Results_WSN'][0,0]['ALE_History'].flatten()
    
    # Convergence_Curves is (30, 200)
    convergence_curves = data['Results_WSN'][0,0]['Convergence_Curves']
    
    # All_Estimated_Nodes is (30, 80, 2)
    all_est = data['Results_WSN'][0,0]['All_Estimated_Nodes']
    
    anchors = data['Anchors']
    unknowns = data['Unknowns']
    
    # 1. Boxplot
    print("Plotting Boxplot...")
    
    # Calculate and print statistics
    mean_val = np.mean(ale_history)
    std_val = np.std(ale_history)
    best_val = np.min(ale_history)
    worst_val = np.max(ale_history)
    median_val = np.median(ale_history)
    
    print("-" * 30)
    print("WSN STATISTICS (30 runs):")
    print(f"Mean ALE: {mean_val:.4f}")
    print(f"Std ALE: {std_val:.4f}")
    print(f"Best ALE: {best_val:.4f}")
    print(f"Worst ALE: {worst_val:.4f}")
    print(f"Median ALE: {median_val:.4f}")
    print("-" * 30)
    
    plt.figure(figsize=(6, 6))
    df = pd.DataFrame({'ALE': ale_history, 'Algorithm': ['DAOA'] * len(ale_history)})
    sns.boxplot(x='Algorithm', y='ALE', data=df, width=0.4, palette="Set2")
    sns.stripplot(x='Algorithm', y='ALE', data=df, color='black', alpha=0.5, jitter=True)
    plt.ylabel('Average Localization Error (m)')
    plt.title('WSN Localization Error Distribution (30 Runs)')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    mean_val = np.mean(ale_history)
    std_val = np.std(ale_history)
    plt.text(0, np.max(ale_history)*0.95, f'Mean: {mean_val:.4f}m\nStd: {std_val:.4f}m', 
             ha='center', va='top', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'WSN_Boxplot_Strict.png'))
    plt.close()
    
    # 2. Convergence with Shading
    print("Plotting Convergence...")
    plt.figure(figsize=(10, 6))
    iterations = np.arange(1, convergence_curves.shape[1] + 1)
    
    mean_curve = np.mean(convergence_curves, axis=0)
    std_curve = np.std(convergence_curves, axis=0)
    
    # Plot all curves faintly
    # for i in range(convergence_curves.shape[0]):
    #     plt.plot(iterations, convergence_curves[i], 'b-', alpha=0.05)
        
    plt.plot(iterations, mean_curve, 'r-', linewidth=2, label='DAOA (Mean)')
    plt.fill_between(iterations, mean_curve - std_curve, mean_curve + std_curve, color='r', alpha=0.2, label='Std Dev')
    
    plt.xlabel('Iteration')
    plt.ylabel('Objective Function (RMSE)')
    plt.title('WSN Optimization Convergence (30 Runs)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'WSN_Convergence_Strict.png'))
    plt.close()
    
    # 3. Topology (Best Run)
    print("Plotting Topology...")
    best_idx = np.argmin(ale_history)
    best_est = all_est[best_idx]
    best_ale = ale_history[best_idx]
    
    plt.figure(figsize=(10, 8))
    plt.scatter(anchors[:, 0], anchors[:, 1], c='r', marker='^', s=100, label='Anchors', edgecolors='k', zorder=3)
    plt.scatter(unknowns[:, 0], unknowns[:, 1], c='g', marker='o', s=50, label='True Position', edgecolors='k', zorder=2)
    plt.scatter(best_est[:, 0], best_est[:, 1], c='b', marker='x', s=50, label='Estimated (DAOA)', linewidths=2, zorder=4)
    
    # Draw error lines
    for i in range(len(unknowns)):
        plt.plot([unknowns[i,0], best_est[i,0]], [unknowns[i,1], best_est[i,1]], 'k-', linewidth=0.5, alpha=0.3, zorder=1)
        
    plt.title(f'WSN Network Topology (Best Run, ALE={best_ale:.4f}m)', fontweight='bold')
    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'WSN_Topology_Strict.png'))
    plt.close()
    
    print("Done. Figures saved to:", fig_dir)

if __name__ == "__main__":
    replot_wsn()
