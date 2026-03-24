import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

def replot_uav():
    # Set output directory
    fig_dir = r'e:\postgraduate\first year\DAOA\Engineering applications and UAV\figures_strict'
    if not os.path.exists(fig_dir):
        os.makedirs(fig_dir)
        
    # Load data
    mat_path = r'e:\postgraduate\first year\DAOA\IHBA_mountain-master\IHBA_mountain-master\results_UAV_strict.mat'
    try:
        data = sio.loadmat(mat_path)
    except FileNotFoundError:
        print(f"Error: {mat_path} not found. Run simulation first.")
        return

    best_scores = data['Best_Scores'].flatten()
    convergence_curves = data['Convergence_Curves']
    threats = data['Threats']
    # dynamic_threats = data['Dynamic_Threats'] # Not used in static 3D plot for simplicity
    uav_paths = data['UAV_Paths']
    
    # Fix: uav_paths loaded as object array containing 1x1 arrays. Convert to float.
    if uav_paths.dtype == object:
        # Extract scalar from each element if it's an array
        try:
            # Try to cast directly first (sometimes works if objects are just numbers)
            uav_paths = uav_paths.astype(float)
        except:
            # If elements are arrays like array([[val]]), extract item
            # Use a flattened list comprehension for speed
            flat_vals = [x.item() if hasattr(x, 'item') else x for x in uav_paths.flat]
            uav_paths = np.array(flat_vals).reshape(uav_paths.shape)
            
    # 1. Convergence Curve with Std Dev
    plt.figure(figsize=(10, 6))
    iterations = np.arange(1, convergence_curves.shape[1] + 1)
    mean_curve = np.mean(convergence_curves, axis=0)
    std_curve = np.std(convergence_curves, axis=0)
    
    plt.plot(iterations, mean_curve, 'b-', linewidth=2, label='DAOA (Mean)')
    plt.fill_between(iterations, mean_curve - std_curve, mean_curve + std_curve, color='b', alpha=0.2, label='Std Dev')
    
    plt.xlabel('Iteration', fontsize=12, fontweight='bold')
    plt.ylabel('Cost Function (Time + Penalty)', fontsize=12, fontweight='bold')
    plt.title('UAV Scheduling Optimization Convergence (30 Runs)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'UAV_Convergence.png'), dpi=300)
    print("Saved UAV_Convergence.png")
    
    # 2. Boxplot of Best Scores
    plt.figure(figsize=(8, 6))
    plt.boxplot(best_scores, patch_artist=True, boxprops=dict(facecolor='lightblue'))
    plt.title('Distribution of Best Fitness Scores (30 Runs)', fontsize=14, fontweight='bold')
    plt.ylabel('Fitness Score', fontsize=12, fontweight='bold')
    plt.xticks([1], ['DAOA'])
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'UAV_Boxplot.png'), dpi=300)
    print("Saved UAV_Boxplot.png")
    
    # Calculate and print statistics
    mean_val = np.mean(best_scores)
    std_val = np.std(best_scores)
    best_val = np.min(best_scores)
    worst_val = np.max(best_scores)
    median_val = np.median(best_scores)
    
    print("-" * 30)
    print("UAV STATISTICS (30 runs):")
    print(f"Mean Fitness: {mean_val:.4f}")
    print(f"Std Deviation: {std_val:.4f}")
    print(f"Best Fitness: {best_val:.4f}")
    print(f"Worst Fitness: {worst_val:.4f}")
    print(f"Median Fitness: {median_val:.4f}")
    print("-" * 30)
    
    # 3. 3D Trajectory Map
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot Threats (Cylinders)
    for threat in threats:
        x_c, y_c, z_c, r = threat
        z = np.linspace(0, 150, 50)
        theta = np.linspace(0, 2*np.pi, 50)
        theta_grid, z_grid = np.meshgrid(theta, z)
        x_grid = r * np.cos(theta_grid) + x_c
        y_grid = r * np.sin(theta_grid) + y_c
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.3, color='r')
        
    # Plot UAV Paths
    colors = plt.cm.jet(np.linspace(0, 1, len(uav_paths)))
    for i, path in enumerate(uav_paths):
        # path is already smooth
        ax.plot(path[:,0], path[:,1], path[:,2], label=f'UAV {i+1}', linewidth=2, color=colors[i])
        ax.scatter(path[0,0], path[0,1], path[0,2], marker='o', color='g', s=50) # Start
        ax.scatter(path[-1,0], path[-1,1], path[-1,2], marker='^', color='b', s=50) # End
        
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Multi-UAV 3D Trajectories (DAOA Optimized)', fontsize=14, fontweight='bold')
    ax.legend()
    
    # Set view angle
    ax.view_init(elev=30, azim=-60)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'UAV_3D_Trajectories.png'), dpi=300)
    plt.close()
    print("Saved UAV_3D_Trajectories.png")

    # 4. Altitude Profiles
    plt.figure(figsize=(10, 6))
    for i, path in enumerate(uav_paths):
        time_steps = np.arange(len(path))
        plt.plot(time_steps, path[:, 2], label=f'UAV {i+1}', linewidth=1.5, color=colors[i])
    
    plt.xlabel('Time Step', fontsize=12, fontweight='bold')
    plt.ylabel('Altitude (m)', fontsize=12, fontweight='bold')
    plt.title('UAV Altitude Profiles', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'UAV_Altitude.png'), dpi=300)
    print("Saved UAV_Altitude.png")

    # 5. Path Curvature Analysis (Turning Angle Distribution)
    all_angles = []
    for path in uav_paths:
        # Calculate velocity vectors: v_k = p_k - p_{k-1}
        velocities = np.diff(path, axis=0)
        # Calculate angles between consecutive velocity vectors
        # cos(theta) = (v_k . v_{k+1}) / (|v_k| |v_{k+1}|)
        for k in range(len(velocities) - 1):
            v1 = velocities[k]
            v2 = velocities[k+1]
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            if norm1 > 1e-6 and norm2 > 1e-6:
                cos_theta = np.dot(v1, v2) / (norm1 * norm2)
                # Clip to [-1, 1] to avoid numerical errors
                cos_theta = np.clip(cos_theta, -1.0, 1.0)
                angle = np.arccos(cos_theta)
                all_angles.append(angle)
    
    plt.figure(figsize=(8, 6))
    plt.hist(all_angles, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Turning Angle (rad)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Distribution of UAV Turning Angles', fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'UAV_Curvature.png'), dpi=300)
    print("Saved UAV_Curvature.png")

if __name__ == "__main__":
    replot_uav()
