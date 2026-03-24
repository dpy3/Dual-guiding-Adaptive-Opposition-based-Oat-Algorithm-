# DAOA (Dual-guiding Adaptive Opposition-based Oat Algorithm)

This repository contains the source code, datasets, and experiment scripts for the paper:
**"Dual-guiding Adaptive Opposition-based Oat Algorithm with Multi-Strategy Fusion for High-Dimensional Engineering Optimization and Multi-UAV Path Planning"**

## Repository Structure

The repository is organized into three main sections corresponding to the experiments in the paper:

### 1. Root Directory (Core Algorithm)
- DAOA.m: The core implementation of the Dual-guiding Adaptive Opposition-based Oat Algorithm.
- DAOA_ablation.m / DAOA_ablation_skeleton.m: Variants used for ablation studies.
- AOO.m, PSO.m, WOA.m, GSA.m, HHO.m, SCA.m, GWO.m: Baseline algorithms used for comparison.
- initialization.m, 
initialization.m, mutations.m: Helper functions for algorithm initialization and mutation.
- Get_Functions_details.m, unc_plot.m: Utility functions for benchmark evaluation and plotting.

### 2. CEC2022_Benchmark (Function Optimization)
Contains scripts to reproduce the statistical results on the CEC2022 test suite.
- un_CEC2022.m: Standard execution script for CEC2022 benchmarks.
- un_page_count_experiments.m: Script used to generate the rigorous 30-run statistical data, ablation studies, and sensitivity analysis presented in the paper.
- cec22_func.mexw64 / cec22_func.cpp: Underlying CEC2022 benchmark functions.
- input_data22/: Directory containing necessary shift and rotation matrices for CEC2022.
- nalyze_results.py: Python script for generating statistical tables and significance test results.

### 3. WSN_Localization (Wireless Sensor Network Application)
Contains the simulation code for the high-dimensional WSN node localization problem based on the DV-Hop model.
- main_WSN_DAOA.m (or equivalent main script): The primary entry point for running the WSN localization experiment.
- Engineering_Problems.m: Definitions of the optimization problem and constraints.
- Associated python scripts (e.g., nalyze_wsn_strict.py) for processing results.

### 4. UAV_Path_Planning (Multi-UAV Dynamic Avoidance Application)
Contains the 3D trajectory planning and dynamic obstacle avoidance simulation for multiple UAVs.
- lyMountain_DAOA.m: Main execution script for the DAOA-based UAV path planner.
- itnessPenalized.m: The objective function evaluating path safety, distance, and altitude.
- data/: Datasets defining the terrain (mountain) and dynamic threat models.

## Requirements
- **MATLAB**: R2021a or newer is recommended for running the .m scripts and MEX files.
- **Python 3.x**: Required only if you wish to run the .py scripts for generating statistical plots and tables (Dependencies: pandas, scipy, matplotlib, 
umpy).

## How to Run

1.  **CEC2022 Benchmarks:**
    Open MATLAB, navigate to the CEC2022_Benchmark folder, and run un_page_count_experiments.m to perform the full statistical evaluation.

2.  **WSN Localization:**
    Open MATLAB, navigate to the WSN_Localization folder, and execute the main WSN script (e.g., main_WSN_DAOA.m or run through un_wsn_strict.m if available) to evaluate localization accuracy (ALE).

3.  **UAV Path Planning:**
    Open MATLAB, navigate to the UAV_Path_Planning folder, and run lyMountain_DAOA.m. This will simulate the multi-UAV flight over mountainous terrain with dynamic obstacle avoidance.

## Data and Code Availability
The datasets and code generated during this study are fully available in this repository to support reproducibility.

