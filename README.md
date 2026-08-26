# Classical Hyperdimensional Computing Regression for Molecular Property Estimation

A systematic benchmarking and research framework for continuous molecular property estimation using Vector Symbolic Architectures (VSA) and Hyperdimensional Computing (HDC).

This repository evaluates the representational capabilities and algorithmic boundaries of purely classical HDC mechanisms for Computer-Aided Drug Discovery (CADD) and virtual screening applications, operating entirely in CPU-friendly and resource-constrained environments.

---

## Project Overview

Continuous variable regression in classical HDC faces architectural challenges known as the "Isotropy Trap", where high-density superposition bundling causes hypervectors to collapse into mutually correlated representations. 

This project explores three core classical regression paradigms across standard physical chemistry benchmarks:
1. **Core-Algebraic Associative Memory**: One-shot bundling with discrete target quantization levels and clean-up memory retrieval (MoleHD baseline control).
2. **Iterative Feedback Regressor**: Multi-cluster local manifold routing updated iteratively via the Delta learning rule (RegHD-style).
3. **Closed-Form Solver**: Damped least-squares Ridge estimation treating the high-dimensional hypervector projection as a linearized kernel space (FLASH-style).

---

## Current Project Progress (Phase 1)

The project follows a two-stage controlled experimental design:

- **Phase 1: Decoder Benchmarking (Current Milestone)**
  - Fixed molecular frontend using classical 1D SMILES N-gram encoding (`MoleHDSMILESEncoder`).
  - Strict Bemis-Murcko Scaffold Splitting (80% Train / 10% Validation / 10% Test) to evaluate Out-of-Distribution (OOD) chemical generalization.
  - Systematic grid sweeps across hypervector dimensionality ($D \in [64, 10000]$), continuous regularization coefficients ($\lambda$), learning rates ($\alpha$), and cluster anchor configurations ($K$).
  - Statistical hypothesis verification using paired non-parametric testing (Wilcoxon Signed-Rank Test) on sample-level residual distributions.

- **Phase 2: Advanced Graph Encoder Integration (Upcoming Milestone)**
  - Upgrading the molecular representation frontend to 2D continuous graph-based Hyperdimensional Fingerprints (HDF) leveraging Fractional Power Encoding (FPE) and Holographic Reduced Representations (HRR).

---

## Repository Structure

```text
classical-hdc-regression/
├── configs/
│   └── grid_search.yaml          # Hyperparameter search space configurations
├── data/                         # Benchmark molecular datasets (ESOL, FreeSolv, Lipophilicity)
├── experiments/
│   ├── phase1_hyperparam_sweep.py # Validation sweep across dimensions and hyperparameters
│   ├── run_phase1_decoders.py    # Phase 1 benchmark runner with automated visualization
│   └── run_phase2_encoders.py    # Phase 2 graph encoder evaluation scripts
├── models/                       # Checkpoints of trained hypervector models
├── notebooks/
│   └── quickstart_demo.ipynb     # Interactive demonstration and tutorial
├── outputs/
│   └── figures/                  # Publication-grade analysis plots
├── src/
│   ├── encoders/                 # Molecular HDC representation encoders
│   │   ├── smiles_encoder.py     # 1D SMILES N-gram encoder
│   │   └── hdf_encoder.py        # 2D Graph HDF encoder wrapper
│   ├── models/                   # Classical HDC regression architectures
│   │   ├── core_algebraic.py     # Quantized associative memory baseline
│   │   ├── iterative_based.py    # Multi-cluster iterative feedback regressor
│   │   └── solver_based.py       # Closed-form regularized linear solver
│   └── utils/
│       ├── dataset.py            # MoleculeNet cleaning and scaffold partitioning
│       └── metrics.py            # Regression metrics and Wilcoxon hypothesis testing
├── download_data.py              # Automated dataset fetching utility
├── requirements.txt              # Environment dependencies
└── README.md                     # Project documentation
```

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/classical-hdc-regression.git
cd classical-hdc-regression
```

### 2. Create and Activate a Virtual Environment
Using Conda (recommended for RDKit and DeepChem compatibility):
```bash
conda create -n hdc_env python=3.10 -y
conda activate hdc_env
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Fetch Datasets
Download the standard MoleculeNet benchmark datasets:
```bash
python download_data.py
```

---

## Usage & Execution

### 1. Run Phase 1 Decoder Benchmark (Seeded Runs & Statistical Testing)
Execute the multi-run seeded benchmark comparing the three decoders on a specific dataset under scaffold split:
```bash
python experiments/run_phase1_decoders.py --dataset esol --dim 512 --iterations 5
```
*Outputs JSON metrics and automated diagnostic figures (error bars, training latency, Wilcoxon residual distributions, and parity scatter plots) to `outputs/figures/phase1/{timestamp}/`.*

### 2. Run Hyperparameter and Dimensionality Sweeps
Execute a full sweep across dimensions ($D \in [64, 4000]$), regularization parameters ($\lambda$), learning rates, and cluster counts:
```bash
python experiments/phase1_hyperparam_sweep.py
```
*Outputs comprehensive sweep records to `outputs/phase1_sweep_results_{timestamp}.csv` and renders analysis figures to `outputs/figures/phase1_sweep/{timestamp}/`.*

### 3. Unified Benchmark Runner
Run custom comparative experiments across datasets, encoders, and split types:
```bash
python run_experiments.py --dataset freesolv --encoder smiles --split_type scaffold --dim 1000 --iterations 5
```

---

## Benchmark Datasets

The framework benchmarks on three standard regression datasets from MoleculeNet:
- **ESOL**: Water solubility estimation ($\log S$, mol/L, 1,128 compounds).
- **FreeSolv**: Hydration free energy calculation ($\Delta G$, kcal/mol, 643 compounds).
- **Lipophilicity**: Octanol/water distribution coefficient ($\log D$ at pH 7.4, 4,200 compounds).

---

## License

This project is released under the MIT License for academic and research purposes.
```