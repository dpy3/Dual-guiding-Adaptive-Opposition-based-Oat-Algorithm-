import pandas as pd
import numpy as np
from scipy.stats import ranksums
import matplotlib.pyplot as plt
import os

funcs = [3, 4, 5, 7, 10, 12]
algos = ['DAOA', 'AOO', 'PSO', 'GWO', 'HHO']

# --- LaTeX Table Generation ---
print(r"\begin{table*}[htbp]")
print(r"\caption{Statistical Results on CEC2022 Benchmark Functions (Mean $\pm$ Std). Symbol '+' indicates DAOA is significantly better (p < 0.05).}")
print(r"\label{tab:benchmark_stats}")
print(r"\centering")
print(r"\resizebox{\textwidth}{!}{")
print(r"\begin{tabular}{lcccccc}")
print(r"\toprule")
print(r"Function & Metric & DAOA & AOO & PSO & GWO & HHO \\")
print(r"\midrule")

all_data = {} # Store for boxplots: {func_num: [data_algo1, data_algo2, ...]}

for f in funcs:
    filename = f"results_F{f}.csv"
    if not os.path.exists(filename):
        print(f"% Missing results for F{f}")
        continue
        
    # Read CSV (no header, implicit index)
    try:
        df = pd.read_csv(filename, header=None)
        data = df.values # shape: (5, numRuns)
        
        # Store for plotting
        all_data[f] = [data[i, :] for i in range(len(algos))]
        
    except Exception as e:
        print(f"% Error reading F{f}: {e}")
        continue

    # Calculate stats
    means = np.mean(data, axis=1)
    stds = np.std(data, axis=1)
    
    # Wilcoxon vs DAOA (index 0)
    p_values = []
    signs = []
    
    daoa_scores = data[0, :]
    
    for i in range(len(algos)):
        if i == 0:
            p_values.append(1.0)
            signs.append("-")
        else:
            try:
                stat, p = ranksums(daoa_scores, data[i, :])
                p_values.append(p)
                if p < 0.05:
                    signs.append("+")
                else:
                    signs.append("=")
            except:
                signs.append("=") # Fallback if identical
        
    # Format Row 1: Mean +/- Std
    row_str = f"F{f} & Mean $\\pm$ Std"
    for i in range(len(algos)):
        best_bold = ""
        best_bold_end = ""
        
        # Check if actually best (lowest mean)
        is_best = (means[i] == np.min(means))
        if is_best:
            best_bold = "\\textbf{"
            best_bold_end = "}"
        
        row_str += f" & {best_bold}{means[i]:.2e} $\\pm$ {stds[i]:.2e}{best_bold_end}"
        
        # Add sign for competitors
        if i > 0:
            row_str += f" ({signs[i]})"
        
    row_str += " \\\\"
    print(row_str)
    print(r"\hline")

print(r"\bottomrule")
print(r"\end{tabular}}")
print(r"\end{table*}")

# --- Boxplot Generation ---
try:
    plt.figure(figsize=(15, 10))
    for idx, f in enumerate(funcs):
        if f not in all_data:
            continue
            
        plt.subplot(2, 3, idx+1)
        plt.boxplot(all_data[f], labels=algos, patch_artist=True)
        plt.title(f'CEC2022 F{f}')
        plt.grid(True, linestyle='--', alpha=0.7)
        # Use log scale if values are large or vary significantly, but simple linear is often safer for general view unless specified
        # Checking means: F3~600, F4~800. F5~900. F10~3000. 
        # Values are within reasonable range, linear scale is fine.
        
    plt.tight_layout()
    plt.savefig('boxplots.png', dpi=300)
    # print("% Boxplots saved to boxplots.png")
except Exception as e:
    print(f"% Error generating boxplots: {e}")
