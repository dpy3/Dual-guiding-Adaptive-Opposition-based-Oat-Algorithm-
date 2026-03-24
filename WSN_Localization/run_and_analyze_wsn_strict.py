import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.io as sio
import os
import math
from scipy.special import gamma
import time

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

# ==========================================
# DAOA Algorithm Implementation (Vectorized)
# ==========================================

class DAOA_Optimizer:
    def __init__(self, pop_size, max_iter, lb, ub, dim, fobj_vec):
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.lb = np.array(lb)
        self.ub = np.array(ub)
        self.dim = dim
        self.fobj_vec = fobj_vec # Expects (Pop, Dim) input, returns (Pop,)
        
        if self.lb.ndim == 0: self.lb = np.full(dim, self.lb)
        if self.ub.ndim == 0: self.ub = np.full(dim, self.ub)

    def initialization(self):
        return np.random.uniform(self.lb, self.ub, (self.pop_size, self.dim))

    def levy_flight(self, n, m, beta):
        num = gamma(1 + beta) * np.sin(np.pi * beta / 2)
        den = gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)
        sigma_u = (num / den)**(1 / beta)
        
        u = np.random.normal(0, sigma_u, (n, m))
        v = np.random.normal(0, 1, (n, m))
        
        z = u / (np.abs(v)**(1 / beta))
        z[np.abs(z) > 100] = 100 * np.sign(z[np.abs(z) > 100])
        return z

    def optimize(self):
        # Step 1: OBL Initialization
        X = self.initialization()
        X_opp = self.lb + self.ub - X
        
        # Evaluate both
        Fit_X = self.fobj_vec(X)
        Fit_Opp = self.fobj_vec(X_opp)
        
        # Selection
        mask = Fit_X <= Fit_Opp
        Pop = np.where(mask[:, np.newaxis], X, X_opp)
        Pop_Fit = np.where(mask, Fit_X, Fit_Opp)
        
        # Best
        best_idx = np.argmin(Pop_Fit)
        Best_Score = Pop_Fit[best_idx]
        Best_X = Pop[best_idx, :].copy()
        
        convergence_curve = np.zeros(self.max_iter)
        convergence_curve[0] = Best_Score
        
        # Parameters
        m = 0.5 * (np.random.rand(self.pop_size) + 0.01) / self.dim
        e = m.copy()
        L = (self.pop_size / self.dim) * np.random.rand(self.pop_size)
        x_param = 3 * np.random.rand(self.pop_size) / self.dim
        g = 9.8 / self.dim
        beta_levy = 1.5
        
        # Expand Best_X for broadcasting
        # Best_X shape (Dim,)
        
        for t in range(self.max_iter):
            c = (1 - (t+1) / self.max_iter)**2
            P_levy = self.levy_flight(self.pop_size, self.dim, beta_levy)
            
            exploit_prob = 0.3 + 0.4 * ((t+1) / self.max_iter)
            
            r1 = np.random.rand(self.pop_size)
            r2 = np.random.rand(self.pop_size)
            
            # Masks for strategies
            mask_exploit = r1 < exploit_prob
            mask_rolling = mask_exploit & (r2 > 0.5)
            mask_ejection = mask_exploit & (r2 <= 0.5)
            mask_explore = ~mask_exploit
            
            X_new = np.zeros_like(Pop)
            
            # Vectorized Strategy 1: Rolling
            if np.any(mask_rolling):
                idx = np.where(mask_rolling)[0]
                n_roll = len(idx)
                
                rand_vals = np.random.rand(n_roll, 1)
                A = self.ub - np.abs(self.ub * ((t+1)/self.max_iter) * np.sin(2*np.pi*rand_vals))
                R = ((m[idx, None]*e[idx, None] + L[idx, None]**2) / self.dim) * (-A + (2*A) * np.random.rand(n_roll, self.dim))
                
                X_new[idx, :] = Best_X + R + c * P_levy[idx, :] * Best_X
                
            # Vectorized Strategy 2: Ejection
            if np.any(mask_ejection):
                idx = np.where(mask_ejection)[0]
                n_ej = len(idx)
                
                k = 0.5 + 0.5 * np.random.rand(n_ej)
                rand_vals = np.random.rand(n_ej, 1)
                B = self.ub - np.abs(self.ub * ((t+1)/self.max_iter) * np.cos(2*np.pi*rand_vals))
                
                # alpha_e calculation
                # randi([0, t])
                rand_ints = np.random.randint(0, t+1 if t > 0 else 1, size=n_ej)
                alpha_e = (1/np.pi) * np.exp(rand_ints / self.max_iter)
                theta = np.pi * np.random.rand(n_ej)
                
                term1 = (2 * k * x_param[idx]**2 * np.sin(2*theta) / (m[idx]*g))
                term2 = ((1 - alpha_e[:, None])/self.dim) * (-B + (2*B) * np.random.rand(n_ej, self.dim))
                J = term1[:, None] * term2
                
                X_new[idx, :] = Best_X + J + c * P_levy[idx, :] * Best_X
                
            # Vectorized Strategy 3: Exploration
            if np.any(mask_explore):
                idx = np.where(mask_explore)[0]
                n_exp = len(idx)
                
                W = (c/np.pi) * (2*np.random.rand(n_exp, self.dim) - 1) * self.ub * (1 - (t+1)/self.max_iter)
                
                # Logic: mod(i, round(pop_size/10))
                # indices i are 0-based.
                mod_val = max(1, round(self.pop_size / 10))
                
                # We need original indices for mod logic
                # idx contains the indices
                orig_idx = idx + 1 # 1-based for MATLAB compat
                
                mask_mean = (orig_idx % mod_val == 0)
                mask_best = (orig_idx % mod_val == 1)
                mask_pop = ~(mask_mean | mask_best)
                
                # Sub-indices within exploration group
                idx_mean = idx[mask_mean]
                idx_best = idx[mask_best]
                idx_pop = idx[mask_pop]
                
                # Careful mapping W to correct rows
                # W has shape (n_exp, dim). We need to select rows corresponding to sub-groups.
                
                if len(idx_mean) > 0:
                    X_new[idx_mean, :] = np.mean(Pop, axis=0) + W[mask_mean, :]
                if len(idx_best) > 0:
                    X_new[idx_best, :] = Best_X + W[mask_best, :]
                if len(idx_pop) > 0:
                    X_new[idx_pop, :] = Pop[idx_pop, :] + W[mask_pop, :]

            # Boundary Check
            X_new = np.clip(X_new, self.lb, self.ub)
            
            # Evaluation
            Fit_New = self.fobj_vec(X_new)
            
            # Greedy Selection
            improve_mask = Fit_New < Pop_Fit
            Pop[improve_mask, :] = X_new[improve_mask, :]
            Pop_Fit[improve_mask] = Fit_New[improve_mask]
            
            # Update Best
            min_fit_idx = np.argmin(Pop_Fit)
            if Pop_Fit[min_fit_idx] < Best_Score:
                Best_Score = Pop_Fit[min_fit_idx]
                Best_X = Pop[min_fit_idx, :].copy()
                
            # Strategy 3: Gaussian Perturbation (Every 10% iterations)
            if (t+1) % math.ceil(self.max_iter * 0.1) == 0:
                gauss_step = 0.01 * (self.ub - self.lb)
                X_gauss = Best_X + gauss_step * np.random.randn(self.dim)
                X_gauss = np.clip(X_gauss, self.lb, self.ub)
                
                # Evaluate single point
                # Reshape to (1, Dim)
                f_gauss = self.fobj_vec(X_gauss.reshape(1, -1))[0]
                
                if f_gauss < Best_Score:
                    Best_Score = f_gauss
                    Best_X = X_gauss.copy()
            
            convergence_curve[t] = Best_Score
            
        return Best_Score, Best_X, convergence_curve

# ==========================================
# WSN Logic (Vectorized)
# ==========================================

def wsn_obj_fun_vec(X, Anchors, Avg_Hop_Size, Hop_Mat, u_idx, Anchor_Num):
    # X: (Pop_Size, 2)
    # Returns: (Pop_Size,)
    
    hops_to_anchors = Hop_Mat[u_idx, :Anchor_Num]
    min_hop = np.min(hops_to_anchors)
    min_idx = np.argmin(hops_to_anchors)
    
    if np.isinf(min_hop):
        return np.full(X.shape[0], 1e10)
    
    my_hop_size = Avg_Hop_Size[min_idx]
    
    # Distances: (P, A)
    # X[:, None, :] shape (P, 1, 2)
    # Anchors[None, :, :] shape (1, A, 2)
    diff = X[:, None, :] - Anchors[None, :, :]
    calc_dists = np.sqrt(np.sum(diff**2, axis=2))
    
    # Estimated: (A,) -> (1, A)
    est_dists = (hops_to_anchors * my_hop_size).reshape(1, -1)
    
    valid_mask = ~np.isinf(est_dists) # (1, A)
    valid_count = np.sum(valid_mask)
    
    if valid_count > 0:
        errors = (est_dists - calc_dists)**2 # (P, A)
        # Sum over valid anchors
        # valid_mask is broadcasted to (P, A)
        sum_sq_error = np.sum(errors * valid_mask, axis=1) # (P,)
        return np.sqrt(sum_sq_error / valid_count)
    else:
        return np.full(X.shape[0], 1e10)

def run_wsn_experiment():
    print("Initializing WSN Simulation (Vectorized)...")
    
    Area_Width = 100
    Area_Height = 100
    Node_Num = 100
    Anchor_Ratio = 0.20
    Anchor_Num = int(Node_Num * Anchor_Ratio)
    Unknown_Num = Node_Num - Anchor_Num
    Comm_Radius = 30
    
    Pop_Size = 30
    Max_Iter = 200
    dim = 2
    lb = [0, 0]
    ub = [Area_Width, Area_Height]
    
    NumRuns = 30
    
    np.random.seed(42)
    Nodes = np.zeros((Node_Num, 2))
    Nodes[:, 0] = np.random.rand(Node_Num) * Area_Width
    Nodes[:, 1] = np.random.rand(Node_Num) * Area_Height
    
    Anchors = Nodes[:Anchor_Num, :]
    Unknowns = Nodes[Anchor_Num:, :]
    
    print("Calculating Network Topology...")
    Distance_Mat = np.zeros((Node_Num, Node_Num))
    Hop_Mat = np.full((Node_Num, Node_Num), np.inf)
    
    for i in range(Node_Num):
        Hop_Mat[i, i] = 0
        diff = Nodes[i,:] - Nodes
        dist = np.sqrt(np.sum(diff**2, axis=1))
        Distance_Mat[i, :] = dist
        
        # Comm Radius
        neighbors = dist <= Comm_Radius
        Hop_Mat[i, neighbors] = 1
        Hop_Mat[i, i] = 0 # reset self
    
    # Floyd-Warshall
    for k in range(Node_Num):
        # Vectorized relaxation
        # H[i,j] = min(H[i,j], H[i,k] + H[k,j])
        # H[i,k] is (N,1), H[k,j] is (1,N)
        sum_hops = Hop_Mat[:, k:k+1] + Hop_Mat[k:k+1, :]
        Hop_Mat = np.minimum(Hop_Mat, sum_hops)
                    
    Avg_Hop_Size = np.zeros(Anchor_Num)
    for i in range(Anchor_Num):
        # Vectorized avg hop
        # Distances between anchors
        dists = np.sqrt(np.sum((Anchors[i,:] - Anchors)**2, axis=1))
        hops = Hop_Mat[i, :Anchor_Num]
        
        valid = (~np.isinf(hops)) & (hops > 0)
        if np.any(valid):
            Avg_Hop_Size[i] = np.sum(dists[valid]) / np.sum(hops[valid])
            
    ALE_History = np.zeros(NumRuns)
    All_Estimated_Nodes = [] 
    Convergence_Curves = np.zeros((NumRuns, Max_Iter))
    
    print(f"Starting Optimization ({NumRuns} Runs)...")
    start_time = time.time()
    
    for run in range(NumRuns):
        np.random.seed(run + 1)
        
        Current_Run_Error_Sum = 0
        Current_Estimated_Nodes = np.zeros((Unknown_Num, 2))
        
        for i in range(Unknown_Num):
            u_idx = Anchor_Num + i
            
            def fobj_wrapper(X):
                return wsn_obj_fun_vec(X, Anchors, Avg_Hop_Size, Hop_Mat, u_idx, Anchor_Num)
            
            optimizer = DAOA_Optimizer(Pop_Size, Max_Iter, lb, ub, dim, fobj_wrapper)
            Best_Score, Best_X, curve = optimizer.optimize()
            
            Current_Estimated_Nodes[i, :] = Best_X
            
            actual_pos = Unknowns[i, :]
            node_error = np.sqrt(np.sum((actual_pos - Best_X)**2))
            Current_Run_Error_Sum += node_error
            
            if i == 0:
                Convergence_Curves[run, :] = curve
        
        Run_ALE = Current_Run_Error_Sum / Unknown_Num
        ALE_History[run] = Run_ALE
        All_Estimated_Nodes.append(Current_Estimated_Nodes)
        
        elapsed = time.time() - start_time
        print(f"  Run {run+1}/{NumRuns}: ALE = {Run_ALE:.4f} m (Elapsed: {elapsed:.1f}s)")
        
    results_dict = {
        'Results_WSN': {
            'ALE_History': ALE_History.reshape(-1, 1),
            'Convergence_Curves': Convergence_Curves,
            'All_Estimated_Nodes': np.array(All_Estimated_Nodes)
        },
        'Anchors': Anchors,
        'Unknowns': Unknowns,
        'Nodes': Nodes
    }
    
    sio.savemat('results_WSN_strict.mat', results_dict)
    return ALE_History, Convergence_Curves, Anchors, Unknowns, Nodes, All_Estimated_Nodes

# Plots
def plot_ale_boxplot(ale_history, save_path='wsn_ale_boxplot_strict.png'):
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
    plt.savefig(save_path)

def plot_convergence_wsn(convergence_data, save_path='wsn_convergence_strict.png'):
    plt.figure(figsize=(10, 6))
    iterations = np.arange(1, convergence_data.shape[1] + 1)
    for i in range(convergence_data.shape[0]):
        plt.plot(iterations, convergence_data[i], 'b-', alpha=0.1)
    mean_curve = np.mean(convergence_data, axis=0)
    plt.plot(iterations, mean_curve, 'r-', linewidth=2, label='DAOA (Mean)')
    plt.xlabel('Iteration')
    plt.ylabel('Objective Function (RMSE)')
    plt.title('WSN Optimization Convergence (30 Runs)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(save_path)

def plot_topology(anchors, unknowns, estimated, ale, save_path='wsn_topology_strict.png'):
    plt.figure(figsize=(10, 8))
    plt.plot(anchors[:,0], anchors[:,1], 'r^', markersize=10, label='Anchors', markeredgecolor='k')
    plt.plot(unknowns[:,0], unknowns[:,1], 'bo', markersize=8, label='Unknown Nodes', alpha=0.7)
    plt.plot(estimated[:,0], estimated[:,1], 'kx', markersize=8, linewidth=1.5, label='Estimated (DAOA)')
    for i in range(len(unknowns)):
        plt.plot([unknowns[i,0], estimated[i,0]], [unknowns[i,1], estimated[i,1]], 'g-', linewidth=0.5, alpha=0.5)
    plt.legend(loc='upper right')
    plt.title(f'WSN Network Topology (Best Run, ALE={ale:.4f}m)')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axis('equal')
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(save_path)

if __name__ == "__main__":
    ale_hist, conv_curves, anchors, unknowns, nodes, all_est = run_wsn_experiment()
    plot_ale_boxplot(ale_hist)
    plot_convergence_wsn(conv_curves)
    best_idx = np.argmin(ale_hist)
    plot_topology(anchors, unknowns, all_est[best_idx], ale_hist[best_idx])
    print("Done.")
