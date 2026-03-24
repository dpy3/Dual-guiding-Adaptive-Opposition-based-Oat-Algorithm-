import numpy as np
from scipy.interpolate import splprep, splev

np.random.seed(100)

# Copied from run_uav_strict.py
class UAVEnvironment:
    def __init__(self):
        self.x_range = [0, 1000]
        self.y_range = [0, 1000]
        self.z_range = [0, 200]
        self.threats = np.array([
            [200, 300, 0, 50],
            [400, 600, 0, 60],
            [600, 200, 0, 45],
            [700, 700, 0, 70],
            [300, 500, 0, 40],
            [800, 400, 0, 55]
        ])
        self.dynamic_threats = np.array([
            [500, 500, 100, 30, 2, -1, 0],
            [300, 700, 120, 25, -1, 1.5, 0]
        ])
        self.num_uavs = 10
        self.waypoints = self._generate_waypoints()

    def _generate_waypoints(self):
        # Generate start and end points for 10 UAVs
        starts = np.zeros((10, 3))
        ends = np.zeros((10, 3))
        
        # Circle starts and ends
        for i in range(10):
            angle = 2 * np.pi * i / 10
            starts[i] = [500 + 450*np.cos(angle), 500 + 450*np.sin(angle), 50]
            # Opposite side
            ends[i] = [500 + 450*np.cos(angle + np.pi), 500 + 450*np.sin(angle + np.pi), 150]
        
        paths = []
        for i in range(self.num_uavs):
            num_wp = 10
            t = np.linspace(0, 1, num_wp)
            path = np.zeros((num_wp, 3))
            for d in range(3):
                path[:, d] = starts[i, d] * (1-t) + ends[i, d] * t
            
            # Add some intermediate random waypoints to make it interesting
            path[1:-1] += np.random.uniform(-30, 30, (num_wp-2, 3))
            paths.append(path)
        return paths

def b_spline_smooth(waypoints, num_points=200):
    tck, u = splprep(waypoints.T, s=0)
    u_new = np.linspace(u.min(), u.max(), num_points)
    new_points = splev(u_new, tck)
    return np.array(new_points).T

def evaluate_schedule(delays, paths, env):
    total_delay = np.sum(delays)
    collision_penalty = 0
    v = 10.0
    dt = 1.0
    
    flight_times = []
    for path in paths:
        dists = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total_len = np.sum(dists)
        flight_times.append(total_len / v)
    
    max_duration = np.max(delays + flight_times)
    num_steps = int(max_duration / dt) + 1
    positions = np.full((len(paths), num_steps, 3), np.inf)
    
    for i, path in enumerate(paths):
        start_t = delays[i]
        end_t = start_t + flight_times[i]
        start_step = int(start_t / dt)
        end_step = int(end_t / dt)
        steps = np.arange(start_step, min(end_step, num_steps))
        if len(steps) == 0: continue
            
        ratios = (steps * dt - start_t) / flight_times[i]
        ratios = np.clip(ratios, 0, 1)
        indices = ratios * (len(path) - 1)
        idx_floor = np.floor(indices).astype(int)
        idx_ceil = np.ceil(indices).astype(int)
        alpha = (indices - idx_floor)[:, np.newaxis]
        positions[i, steps] = (1 - alpha) * path[idx_floor] + alpha * path[idx_ceil]
        
    safe_dist = 20.0
    collisions = 0
    for t in range(num_steps):
        active_uavs = np.where(np.isfinite(positions[:, t, 0]))[0]
        if len(active_uavs) < 2: continue
        current_pos = positions[active_uavs, t]
        diff = current_pos[:, np.newaxis, :] - current_pos[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=2)
        triu_indices = np.triu_indices(len(active_uavs), k=1)
        if np.any(dists[triu_indices] < safe_dist):
            collisions += np.sum(dists[triu_indices] < safe_dist)
            
    return collisions

import scipy.io as sio

# ... existing code ...

env = UAVEnvironment()
smooth_paths = []
for wp in env.waypoints:
    smooth_paths.append(b_spline_smooth(wp, num_points=200))

print(f"Checking collisions for 0 delay...")
collisions = evaluate_schedule(np.zeros(10), smooth_paths, env)
print(f"Collisions at 0 delay: {collisions}")

# Load results
try:
    data = sio.loadmat('results_UAV_strict.mat')
    best_delays_all = data['All_Best_Delays']
    
    # Load paths from results to ensure consistency
    if 'UAV_Paths' in data:
        # Robust path extraction
        loaded_paths = data['UAV_Paths']
        smooth_paths = []
        
        # Check if it's (10, 200, 3) directly or (10,) object array
        if loaded_paths.ndim == 3:
             # Likely (10, 200, 3) of objects (1x1 arrays)
             num_uavs = loaded_paths.shape[0]
             for i in range(num_uavs):
                 path_obj = loaded_paths[i] # (200, 3)
                 path_float = np.zeros(path_obj.shape)
                 for r in range(path_obj.shape[0]):
                     for c in range(path_obj.shape[1]):
                         val = path_obj[r, c]
                         if isinstance(val, np.ndarray):
                             path_float[r, c] = val.item()
                         else:
                             path_float[r, c] = val
                 smooth_paths.append(path_float)
        elif loaded_paths.ndim == 1 or (loaded_paths.ndim == 2 and loaded_paths.shape[0] == 1):
             # Likely (10,) object array where each element is (200, 3)
             flat_paths = loaded_paths.flatten()
             for p in flat_paths:
                 if isinstance(p, np.ndarray):
                     smooth_paths.append(p.astype(float))
                 else:
                     print(f"Unknown path type: {type(p)}")
        else:
             print(f"Unknown paths shape: {loaded_paths.shape}")
             
        print(f"Loaded {len(smooth_paths)} paths from results file.")
    else:
        print("Warning: UAV_Paths not found in results, using generated paths (MIGHT BE WRONG SEED)")

    print(f"\nChecking optimized results from {len(best_delays_all)} runs...")
    
    total_collisions = 0
    safe_runs = 0
    
    for i, delays in enumerate(best_delays_all):
        # Ensure delays is 1D array
        if delays.ndim > 1:
            delays = delays.flatten()
            
        cols = evaluate_schedule(delays, smooth_paths, env)
        total_collisions += cols
        if cols == 0:
            safe_runs += 1
        else:
            print(f"Run {i+1} has {cols} collisions!")
            
    print(f"Total Collisions across 30 runs: {total_collisions}")
    print(f"Safe Runs: {safe_runs}/{len(best_delays_all)}")
    print(f"Collision Free Rate: {safe_runs/len(best_delays_all)*100:.2f}%")
    
except Exception as e:
    print(f"Could not load or verify results_UAV_strict.mat: {e}")

