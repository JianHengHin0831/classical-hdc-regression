# Classical Hyperdimensional Computing Regression for Molecular Property Estimation

A systematic benchmarking and research framework for continuous molecular property estimation using **Vector Symbolic Architectures (VSA)** and **Hyperdimensional Computing (HDC)**.

This repository accompanies the Master of Artificial Intelligence research project at the **Faculty of Computer Science & Information Technology, Universiti Malaya (2026)**:  
> *"A Comparative Analysis of Classical Hyperdimensional Regression Frameworks for Virtual Screening and Molecular Property Estimation"*

The framework evaluates the representational limits and algorithmic boundaries of purely classical, backpropagation-free HDC mechanisms for Computer-Aided Drug Design (CADD), operating **entirely in a pure CPU environment** (discrete GPU disabled) with native Rust acceleration.

---

## Key Highlights & Findings

Continuous variable regression in classical HDC faces the **"Isotropy Trap"**, where one-shot superposition bundling and binarisation squash magnitude information and collapse hypervectors into mutually correlated noise. Through a two-stage controlled experimental design under strict **80/10/10 Bemis-Murcko Scaffold Splitting**, this project demonstrates:

1. **Quantifying Baseline Collapse (Phase 1)**: Traditional Core-Algebraic associative memory (`MoleHD` style) breaks down on unseen molecular scaffolds, producing negative test $R^2$ across all benchmarks (as low as $-1.689$ on FreeSolv).
2. **Decoder Comparison & Dimensionality Saturation**: Multi-cluster **Iterative Feedback** (`RegHD`-style) and regularised **Closed-Form Solvers** (`FLASH`-style) both escape the isotropy trap. Hypervector dimensionality saturates proportionally to dataset size ($D \approx 1,000\text{–}2,000$, with optimal Phase 2 configurations scaling up to $D = 4,000$).
3. **Graph Topology & Macroscopic Scale Breakthrough (Phase 2)**: Replacing 1D SMILES with our **Advanced Hyperdimensional Fingerprint (Advanced HDF)**—integrating FFT-accelerated Holographic Reduced Representations (HRR), $L$-hop parameterless message passing, and Fractional Power Encoding (FPE) for macroscopic attributes—boosts Lipophilicity $R^2$ by **+88.8%** ($+0.239$ absolute, $+88.8\%$ relative; $0.269 \to 0.508$, Holm-adjusted $p = 0.00586$).
4. **Cross-Paradigm Synergy & Edge Efficiency**: Coupling Advanced HDF with the **Closed-Form Solver** yields the optimal accuracy-efficiency trade-off: achieving **$R^2 = 0.700$ on ESOL**, **$0.560$ on FreeSolv**, and **$0.547$ on Lipophilicity**, outperforming the evaluated SVM and DNN baselines while training in **$< 0.7\text{s}$** (about 100× faster than CPU DNN on Lipophilicity) and inferring at **$\sim 3.6\text{–}9.6\ \mu\text{s/molecule}$**.

---

## Benchmark Summary (80/10/10 Scaffold Split, Pure CPU)

All experiments were executed on a standard laptop CPU (**12th Gen Intel Core i5-12450H, 16 GB RAM, GPU disabled**). Values report `Mean ± Std` across independent random seeds.

| Dataset | Model Architecture | Test $R^2 \uparrow$ | Test RMSE $\downarrow$ | Train Time (s) | Infer / Mol ($\mu$s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ESOL**<br>($N=1,128$) | Core-Algebraic (Baseline) | $-0.028 \pm 0.058$ | $2.087 \pm 0.054$ | $0.019 \pm 0.002$ | $5.0 \pm 1.0$ |
| | 1D SMILES + Iterative | $0.670 \pm 0.035$ | $1.182 \pm 0.072$ | $1.709 \pm 0.068$ | $10.1 \pm 2.7$ |
| | 1D SMILES + Solver | $0.622 \pm 0.027$ | $1.275 \pm 0.048$ | $0.044 \pm 0.020$ | $7.2 \pm 3.6$ |
| | Advanced HDF + Iterative | $0.659 \pm 0.029$ | $1.201 \pm 0.050$ | $5.861 \pm 0.396$ | $24.1 \pm 6.9$ |
| | **Advanced HDF + Solver (Ours)** | **$0.700 \pm 0.011$** | **$1.136 \pm 0.037$** | **$0.031 \pm 0.002$** | **$3.6 \pm 4.4$** |
| | SVM (2048-bit ECFP4) | $0.480 \pm 0.078$ | $1.494 \pm 0.141$ | $0.450 \pm 0.028$ | $999.0 \pm 343.5$ |
| | DNN (2048-bit ECFP4) | $0.363 \pm 0.049$ | $1.655 \pm 0.096$ | $8.311 \pm 3.350$ | $7.0 \pm 3.5$ |
| **FreeSolv**<br>($N=643$) | Core-Algebraic (Baseline) | $-1.689 \pm 0.913$ | $6.569 \pm 0.528$ | $0.0004 \pm 0.0005$ | $5.0 \pm 1.0$ |
| | 1D SMILES + Iterative | $0.416 \pm 0.119$ | $3.116 \pm 0.200$ | $1.761 \pm 0.059$ | $20.9 \pm 7.1$ |
| | 1D SMILES + Solver | $0.357 \pm 0.130$ | $3.165 \pm 0.109$ | $0.017 \pm 0.003$ | $12.4 \pm 6.2$ |
| | Advanced HDF + Iterative | $0.541 \pm 0.127$ | $2.732 \pm 0.116$ | $1.718 \pm 0.179$ | $5.5 \pm 7.0$ |
| | **Advanced HDF + Solver (Ours)** | **$0.560 \pm 0.133$** | **$2.579 \pm 0.110$** | **$0.013 \pm 0.002$** | $9.6 \pm 7.9$ |
| | SVM (2048-bit ECFP4) | $0.135 \pm 0.048$ | $3.728 \pm 0.409$ | $0.123 \pm 0.027$ | $360.7 \pm 84.2$ |
| | DNN (2048-bit ECFP4) | $-0.131 \pm 0.118$ | $4.243 \pm 0.367$ | $4.845 \pm 2.218$ | $13.3 \pm 6.8$ |
| **Lipophilicity**<br>($N=4,200$) | Core-Algebraic (Baseline) | $-0.012 \pm 0.026$ | $1.197 \pm 0.041$ | $0.007 \pm 0.001$ | $3.3 \pm 1.2$ |
| | 1D SMILES + Iterative | $0.269 \pm 0.027$ | $1.017 \pm 0.032$ | $3.147 \pm 0.087$ | $3.3 \pm 1.2$ |
| | 1D SMILES + Solver | $0.270 \pm 0.025$ | $1.008 \pm 0.018$ | $0.701 \pm 0.030$ | $5.2 \pm 1.8$ |
| | Advanced HDF + Iterative | $0.508 \pm 0.039$ | $0.833 \pm 0.039$ | $23.847 \pm 1.096$ | $25.5 \pm 3.8$ |
| | **Advanced HDF + Solver (Ours)** | **$0.547 \pm 0.019$** | **$0.794 \pm 0.023$** | **$0.666 \pm 0.015$** | $3.8 \pm 1.2$ |
| | SVM (2048-bit ECFP4) | $0.456 \pm 0.029$ | $0.870 \pm 0.027$ | $8.369 \pm 0.240$ | $3,564.6 \pm 188.5$ |
| | DNN (2048-bit ECFP4) | $0.392 \pm 0.010$ | $0.920 \pm 0.024$ | $66.483 \pm 36.771$ | $23.1 \pm 12.8$ |

---

## Experimental Framework & Architecture

1. **Phase 1 — Decoder Benchmarking** (Fixed 1D SMILES N-gram Encoder):
   - **Core-Algebraic Associative Memory**: One-shot bundling with discrete target quantisation levels ($K$) and cosine clean-up memory.
   - **Iterative Feedback Regressor**: Multi-cluster ($K \in \{1,2,4,8\}$) local manifold routing updated iteratively via the Delta rule.
   - **Closed-Form Solver**: $L_2$-regularised damped least-squares Ridge estimator solving $w^* = (Z^T Z + \lambda I)^{-1} Z^T y$ in one deterministic step.
2. **Phase 2 — Advanced HDF Graph Encoder**:
   - **Atomic Embedding**: Five discrete atomic attributes (element, degree, formal charge, H-count, aromaticity) + optional chirality permutation mapped via isotropic Gaussian codebooks.
   - **Multi-Hop Propagation**: Parameterless $L$-hop neighbourhood aggregation via FFT-accelerated HRR circular convolution ($\mathcal{O}(D \log D)$).
   - **Multiscale Readout & FPE**: Residual skip-connection pooling paired with Fractional Power Encoding (FPE) of heavy atom count and topological diameter.
3. **External Baselines**:
   - Grid-tuned RBF-SVM and regularised MLP-DNN (`128-64`) operating on 2048-bit ECFP4 Morgan fingerprints under identical scaffold splits.

---

## Repository Structure

```text
classical-hdc-regression/
├── configs/
│   ├── best_phase1_params.yaml
│   ├── best_phase2_params.yaml
│   ├── table_4_3_solver_params.yaml
│   └── grid_search.yaml              # Phase 1 & Phase 2 hyperparameter search spaces
├── data/                             # Downloaded datasets (not tracked in Git)
├── experiments/
│   ├── phase1_hyperparam_sweep.py
│   ├── phase2_hyperparam_sweep.py
│   ├── run_generalizability.py
│   ├── run_ml_dl_baselines.py        # External SVM/DNN baselines
│   ├── run_phase1_decoders.py
│   ├── run_phase2_encoders.py
│   └── utils/
├── notebooks/
│   └── quickstart_demo.ipynb
├── outputs/                          # Generated results and figures (not tracked in Git)
├── src/
│   ├── encoders/
│   │   ├── advanced_encoder.py
│   │   ├── hdf_encoder.py
│   │   ├── lib.rs                   # Native Rust extension source
│   │   └── smiles_encoder.py
│   ├── models/
│   │   ├── core_algebraic.py
│   │   ├── iterative_based.py
│   │   └── solver_based.py
│   └── utils/
│       ├── dataset.py
│       └── metrics.py
├── Cargo.toml                        # Rust extension manifest
├── evaluate_smiles_solver_timing.py  # Standalone single-fit solver timing verification script
├── download_data.py                  # Automated dataset fetching utility
├── LICENSE                          
├── run_experiments.py                # Unified benchmark runner
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/JianHengHin0831/classical-hdc-regression.git
cd classical-hdc-regression
```

### 2. Create and Activate Environment
Tested with Python 3.10.20, RDKit (v2026.03.1), DeepChem (v2.8.0), NumPy (v2.2.6), SciPy (v1.15.2), and Scikit-learn (v1.7.2). Native graph acceleration uses Rust (PyO3 / Rayon) and Maturin.
Install the Rust toolchain before building the extension. Run the Maturin build from the repository root.
```bash
conda create -n hdf_env python=3.10 -y
conda activate hdf_env
pip install -r requirements.txt
pip install maturin
maturin develop --release
```

### 3. Fetch Datasets
Download and prepare the MoleculeNet benchmark datasets (ESOL, FreeSolv, Lipophilicity):
```bash
python download_data.py
```

---

## Usage & Reproducibility

### Phase 1: Decoder Benchmarking & Hyperparameter Sweeps
```bash
# Run Phase 1 multi-seed decoder comparison & Wilcoxon significance testing
python experiments/run_phase1_decoders.py --datasets esol --dim 512 --iterations 10

# Run full Phase 1 hyperparameter & dimensionality saturation sweep
python experiments/phase1_hyperparam_sweep.py

# Run the unified benchmark runner
python run_experiments.py --dataset freesolv --encoder smiles --split_type scaffold --dim 1000 --iterations 10
```

### Phase 2: Advanced HDF Graph Encoder & Transferability
```bash
# Run Phase 2 graph encoder evaluation (Advanced HDF vs. 1D SMILES; default decoder: iterative)
python experiments/run_phase2_encoders.py

# Run Phase 2 hyperparameter sweep and cross-paradigm generalizability evaluation
python experiments/phase2_hyperparam_sweep.py
python experiments/run_generalizability.py

# Evaluate the Solver with fixed Table 4.3 lambdas (no timed 50-value lambda sweep)
python experiments/run_phase2_encoders.py --decoder solver --config configs/table_4_3_solver_params.yaml

# Run the external SVM/DNN baselines
python experiments/run_ml_dl_baselines.py

# Verify single-fit solver timing (requires the archived sweep files under outputs/)
python evaluate_smiles_solver_timing.py
```
> **Important:** When using `--decoder solver`, pass a config containing `l2_reg` for both encoders. If a lambda is missing, the runner performs a 50-value validation search inside the timed training block. The Table 4.3 config above supplies fixed lambdas.

The phase runners save timestamped results and figures under their corresponding `outputs/` subdirectories.

---

## Author & Acknowledgments

- **Author**: Hin Jian Heng ([JianHengHin0831](https://github.com/JianHengHin0831))
- **Supervisor**: Prof. Dr. Loo Chu Kiong
- **Institution**: Faculty of Computer Science & Information Technology, Universiti Malaya (UM), Kuala Lumpur

## Citation

If you use this project, please cite:

```bibtex
@software{hin2026classicalhdc,
  author  = {Hin Jian Heng},
  title   = {Classical Hyperdimensional Computing Regression for Molecular Property Estimation},
  year    = {2026},
  url     = {https://github.com/JianHengHin0831/classical-hdc-regression}
}
```

The ESOL, FreeSolv, and Lipophilicity datasets are from MoleculeNet:

> Wu, Z.; Ramsundar, B.; Feinberg, E. N.; Gomes, J.; Geniesse, C.; Pappu, A. S.; Leswing, K.; Pande, V. “MoleculeNet: a benchmark for molecular machine learning.” *Chemical Science* 9 (2018): 513–530. https://doi.org/10.1039/C7SC02664A

## License

This project is released under the MIT License.