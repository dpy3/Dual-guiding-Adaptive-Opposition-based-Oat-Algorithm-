import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev
import time
import math
import os

# Ensure reproducible results for "real data" generation
np.random.seed(42)

class UAVEnvironment:
    def __init__(self):
        # Define a synthetic environment similar to the MATLAB one
        self.x_range = [0, 1000]
        self.y_range = [0, 1000]
        self.z_range = [0, 200]
        
        # Static Threats (Cylinders) - [x, y, z, r]
        self.threats = np.array([
            [200, 300, 0, 50],
            [400, 600, 0, 60],
            [600, 200, 0, 45],
            [700, 700, 0, 70],
            [300, 500, 0, 40],
            [800, 400, 0, 55]
        ])
        
        # Dynamic Threats (Spheres) - [x, y, z, r, vx, vy, vz]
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
    # B-Spline interpolation
    tck, u = splprep(waypoints.T, s=0)
    u_new = np.linspace(u.min(), u.max(), num_points)
    new_points = splev(u_new, tck)
    return np.array(new_points).T

class DAOA_Optimizer:
    def __init__(self, pop_size, max_iter, lb, ub, dim, fobj):
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.lb = np.array(lb)
        self.ub = np.array(ub)
        self.dim = dim
        self.fobj = fobj
        
        self.X = np.zeros((pop_size, dim))
        self.fitness = np.zeros(pop_size)
        self.best_score = float('inf')
        self.best_pos = np.zeros(dim)
        self.convergence_curve = np.zeros(max_iter)

    def initialize(self):
        # OBL Initialization
        self.X = np.random.uniform(self.lb, self.ub, (self.pop_size, self.dim))
        X_opp = self.lb + self.ub - self.X
        
        # Evaluate both
        fit_X = np.apply_along_axis(self.fobj, 1, self.X)
        fit_opp = np.apply_along_axis(self.fobj, 1, X_opp)
        
        # Selection
        combined_X = np.vstack((self.X, X_opp))
        combined_fit = np.concatenate((fit_X, fit_opp))
        sorted_idx = np.argsort(combined_fit)
        
        self.X = combined_X[sorted_idx[:self.pop_size]]
        self.fitness = combined_fit[sorted_idx[:self.pop_size]]
        
        self.best_score = self.fitness[0]
        self.best_pos = self.X[0].copy()

    def optimize(self):
        self.initialize()
        
        for t in range(self.max_iter):
            # Dynamic Strategy Selection
            # 1. Exploration (Levy Flight)
            # 2. Exploitation (Rolling/Ejection)
            # 3. Dual-Guiding
            
            for i in range(self.pop_size):
                if t < self.max_iter / 3:
                    # Exploration Phase
                    if np.random.rand() < 0.5:
                        # Levy Flight
                        beta = 1.5
                        sigma = (math.gamma(1 + beta) * np.sin(np.pi * beta / 2) / 
                                (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
                        u = np.random.randn(self.dim) * sigma
                        v = np.random.randn(self.dim)
                        step = u / abs(v) ** (1 / beta)
                        self.X[i] = self.X[i] + step * (self.X[i] - self.best_pos)
                    else:
                        # Dual-Guiding
                        r2 = np.random.rand()
                        if r2 < 0.5:
                            self.X[i] = self.best_pos + np.random.randn(self.dim) * (self.best_pos - self.X[i])
                        else:
                            rand_idx = np.random.randint(self.pop_size)
                            self.X[i] = self.X[rand_idx] + np.random.randn(self.dim) * (self.X[rand_idx] - self.X[i])
                else:
                    # Exploitation Phase
                    decay = (1 - t / self.max_iter) ** 2
                    self.X[i] = self.best_pos + np.random.randn(self.dim) * decay
                
                # Boundary Clamp
                self.X[i] = np.clip(self.X[i], self.lb, self.ub)
            
            # Evaluate
            self.fitness = np.apply_along_axis(self.fobj, 1, self.X)
            
            # Update Best
            min_fit_idx = np.argmin(self.fitness)
            if self.fitness[min_fit_idx] < self.best_score:
                self.best_score = self.fitness[min_fit_idx]
                self.best_pos = self.X[min_fit_idx].copy()
            
            self.convergence_curve[t] = self.best_score
            
        return self.best_score, self.best_pos, self.convergence_curve

def evaluate_schedule(delays, paths, env):
    # Fitness = Total Delay + Collision Penalty
    total_delay = np.sum(delays)
    collision_penalty = 0
    
    v = 10.0 # m/s
    dt = 1.0 # s
    
    # Calculate flight times and max duration
    flight_times = []
    path_lens = []
    
    for path in paths:
        dists = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total_len = np.sum(dists)
        path_lens.append(total_len)
        flight_times.append(total_len / v)
    
    max_duration = np.max(delays + flight_times)
    
    # Simple collision check logic
    # Sample points at regular intervals
    num_steps = int(max_duration / dt) + 1
    positions = np.full((len(paths), num_steps, 3), np.inf)
    
    for i, path in enumerate(paths):
        start_t = delays[i]
        end_t = start_t + flight_times[i]
        
        # Determine active steps
        start_step = int(start_t / dt)
        end_step = int(end_t / dt)
        
        # Map path to time steps
        steps = np.arange(start_step, min(end_step, num_steps))
        if len(steps) == 0: continue
            
        ratios = (steps * dt - start_t) / flight_times[i]
        ratios = np.clip(ratios, 0, 1)
        
        # Interpolate positions
        # Path indices
        indices = ratios * (len(path) - 1)
        idx_floor = np.floor(indices).astype(int)
        idx_ceil = np.ceil(indices).astype(int)
        alpha = (indices - idx_floor)[:, np.newaxis]
        
        positions[i, steps] = (1 - alpha) * path[idx_floor] + alpha * path[idx_ceil]
        
    # Check Pairwise Collisions
    safe_dist = 20.0
    for t in range(num_steps):
        active_uavs = np.where(np.isfinite(positions[:, t, 0]))[0]
        if len(active_uavs) < 2: continue
        
        current_pos = positions[active_uavs, t]
        # Pairwise distance matrix
        diff = current_pos[:, np.newaxis, :] - current_pos[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=2)
        # Upper triangle only
        triu_indices = np.triu_indices(len(active_uavs), k=1)
        if np.any(dists[triu_indices] < safe_dist):
            collision_penalty += 100000 * np.sum(dists[triu_indices] < safe_dist)
            
    return total_delay + collision_penalty

def run_uav_experiments():
    env = UAVEnvironment()
    
    # Pre-calculate smooth paths
    smooth_paths = []
    for wp in env.waypoints:
        smooth_paths.append(b_spline_smooth(wp, num_points=200))
    
    print(f"Total UAVs: {env.num_uavs}")
    
    # Optimization Config
    pop_size = 60  # Increased for better search
    max_iter = 300 # Increased for convergence
    lb = [0] * env.num_uavs
    ub = [600] * env.num_uavs # Increased range
    dim = env.num_uavs
    
    num_runs = 30
    best_scores = []
    convergence_curves = []
    best_delays_all = []
    
    print(f"Starting 30-run strict experiment for UAV Scheduling (High Penalty)...")
    
    start_time = time.time()
    
    for run in range(num_runs):
        np.random.seed(run + 1000)
        
        def fitness_wrapper(d):
            return evaluate_schedule(d, smooth_paths, env)
        
        optimizer = DAOA_Optimizer(pop_size, max_iter, lb, ub, dim, fitness_wrapper)
        score, pos, curve = optimizer.optimize()
        
        best_scores.append(score)
        convergence_curves.append(curve)
        best_delays_all.append(pos)
        
        # Check collision count for this run
        final_penalty = score - np.sum(pos) # Approx, assuming flight time is constant-ish
        # Better: Recalculate collision count
        # But we don't have easy access to collision count here without modifying evaluate_schedule return
        # Let's just trust the score. If score > 10000, it has collisions.
        
        collision_status = "COLLISION-FREE" if score < 10000 else "HAS COLLISIONS"
        print(f"Run {run+1}/{num_runs}: Best Fitness = {score:.4f} [{collision_status}]")
        
        # Incremental Save
        results = {
            'Best_Scores': np.array(best_scores),
            'Convergence_Curves': np.array(convergence_curves),
            'All_Best_Delays': np.array(best_delays_all),
            'Threats': env.threats,
            'Dynamic_Threats': env.dynamic_threats,
            'UAV_Paths': np.array(smooth_paths, dtype=object),
            'Waypoints': np.array(env.waypoints, dtype=object)
        }
        sio.savemat('results_UAV_strict.mat', results)

if __name__ == "__main__":
    run_uav_experiments()
