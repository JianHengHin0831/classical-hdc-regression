import os
import sys
import time
import json
import argparse
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, normalize

# Ensure imports from the root src directory work when executing from experiments/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.dataset import load_and_clean_dataset, scaffold_split
from src.utils.metrics import (
    calculate_regression_metrics,
    aggregate_seeded_runs,
    compute_wilcoxon_signed_rank,
    format_metrics_summary
)
from src.encoders.smiles_encoder import MoleHDSMILESEncoder
from src.models.core_algebraic import CoreAlgebraicHDRegressor
from src.models.iterative_based import IterativeFeedbackHDRegressor
from src.models.solver_based import ClosedFormSolverHDRegressor


# =====================================================================
# 1. Argument Parser (Phase 1: Fixed SMILES Encoder + Scaffold Split)
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1: HDC Decoder Benchmarking and Comprehensive Visualization."
    )
    parser.add_argument("--dataset", type=str, default="esol", choices=["esol", "freesolv", "lipophilicity"],
                        help="Benchmark dataset for Phase 1.")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory containing benchmark datasets.")
    parser.add_argument("--dim", type=int, default=512,
                        help="Hypervector dimensionality (D).")
    parser.add_argument("--gramsize", type=int, default=3,
                        help="N-gram window size for 1D SMILES encoder.")
    parser.add_argument("--iterations", type=int, default=5,
                        help="Number of seeded cross-validation runs (n >= 5).")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Root directory for saving evaluation results and figures.")
    return parser.parse_args()


# =====================================================================
# 2. JSON Serialization Helper (Preventing NumPy type serialization errors)
# =====================================================================
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return super().default(obj)


# =====================================================================
# 3. Model Benchmark Execution
# =====================================================================
def run_phase1_model(model_key, smiles_list, targets, data_HV, iterations):
    metrics_history = []
    all_test_errors = []
    last_run_data = {}  # Store predictions from the final iteration for scatter plotting
    
    print(f"\n--- Running Paradigm: {model_key.upper()} ({iterations} Seeded Runs) ---")
    
    for run_idx in range(iterations):
        seed = 42 + run_idx * 100
        np.random.seed(seed)
        
        # 1. Fixed Phase 1 partitioning: 80/10/10 Scaffold Split
        X_tr, X_val, X_te, y_tr, y_val, y_te = scaffold_split(
            smiles_list, targets, data_HV=data_HV, 
            frac_train=0.8, frac_valid=0.1, frac_test=0.1,
            random_state=seed
        )
        
        # 2. Target Z-Score Standardization
        y_scaler = StandardScaler()
        y_tr_scaled = y_scaler.fit_transform(np.asarray(y_tr).reshape(-1, 1)).flatten()
        y_val_scaled = y_scaler.transform(np.asarray(y_val).reshape(-1, 1)).flatten()
        
        # 3. Feature Normalization (StandardScaler + L2 Normalization)
        x_scaler = StandardScaler()
        X_tr_scaled = x_scaler.fit_transform(X_tr)
        X_val_scaled = x_scaler.transform(X_val)
        X_te_scaled = x_scaler.transform(X_te)
        
        X_tr_scaled = normalize(X_tr_scaled, norm='l2')
        X_val_scaled = normalize(X_val_scaled, norm='l2')
        X_te_scaled = normalize(X_te_scaled, norm='l2')
        
        # 4. Model Training and Latency Profiling
        start_time = time.time()
        
        if model_key == "core_algebraic":
            model = CoreAlgebraicHDRegressor(num_levels=100, seed=seed)
            model.fit(X_tr_scaled, y_tr_scaled)
            
        elif model_key == "iterative":
            model = IterativeFeedbackHDRegressor(
                num_models=4, learning_rate=0.005, cluster_lr=0.05, epochs=100
            )
            model.fit(X_tr_scaled, y_tr_scaled)
            
        elif model_key == "solver":
            model = ClosedFormSolverHDRegressor()
            model.tune_lambda(X_tr_scaled, y_tr_scaled, X_val_scaled, y_val_scaled)
            
        train_time = time.time() - start_time
        
        # 5. Prediction and Inverse Target Scaling
        y_pred_scaled = model.predict(X_te_scaled)
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_te_true = np.asarray(y_te, dtype=np.float64).flatten()
        
        # 6. Metric Computation and Tracking
        run_metrics = calculate_regression_metrics(y_te_true, y_pred)
        run_metrics["runtime_sec"] = float(train_time)
        metrics_history.append(run_metrics)
        
        test_errors = np.abs(y_te_true - y_pred)
        all_test_errors.extend(test_errors)
        
        print(f"  [Run {run_idx+1:02d}] R2: {run_metrics['r2']:7.4f} | "
              f"RMSE: {run_metrics['rmse']:7.4f} | "
              f"MAE: {run_metrics['mae']:7.4f} | "
              f"Time: {train_time:5.2f}s")
              
        if run_idx == iterations - 1:
            last_run_data = {"y_true": y_te_true, "y_pred": y_pred}
              
    summary = aggregate_seeded_runs(metrics_history)
    return summary, np.array(all_test_errors), last_run_data, metrics_history


# =====================================================================
# 4. Academic Plotting Module (Matplotlib / Seaborn)
# =====================================================================
def plot_phase1_evaluations(results_dict, errors_dict, last_runs_dict, wilcoxon_res, fig_dir, dataset_name):
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif'})
    
    models = [m for m in ["core_algebraic", "iterative", "solver"] if m in results_dict]
    model_labels = {
        "core_algebraic": "Core Algebraic\n(Baseline)",
        "iterative": "Iterative Feedback\n(RegHD)",
        "solver": "Closed-Form Solver\n(FLASH-style)"
    }
    labels = [model_labels[m] for m in models]
    colors = ["#E74C3C", "#F39C12", "#2ECC71"]
    
    # -------------------------------------------------------------
    # Figure 1: Bar Chart of Regression Metrics with Standard Deviation Error Bars
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    metrics = ["r2", "rmse", "mae"]
    metric_titles = ["R2 Score (Higher is Better)", "RMSE (Lower is Better)", "MAE (Lower is Better)"]
    
    for idx, (met, title) in enumerate(zip(metrics, metric_titles)):
        means = [results_dict[m][f"{met}_mean"] for m in models]
        stds = [results_dict[m][f"{met}_std"] for m in models]
        
        bars = axes[idx].bar(labels, means, yerr=stds, capsize=6, color=colors[:len(models)], alpha=0.88, edgecolor="black")
        axes[idx].set_title(title, fontweight="bold", fontsize=12)
        axes[idx].set_ylabel(met.upper())
        
        # Annotate values on top of bars
        for bar, mean, std in zip(bars, means, stds):
            y_pos = bar.get_height() + (std if mean >= 0 else -std * 2)
            axes[idx].text(bar.get_x() + bar.get_width()/2., y_pos,
                           f"{mean:.3f}+/-{std:.3f}", ha='center', va='bottom' if mean >= 0 else 'top', fontsize=9, fontweight='bold')
    
    plt.suptitle(f"Phase 1: Overall Regression Performance on {dataset_name.upper()} (Scaffold Split)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_regression_metrics_bar.png"), dpi=300)
    fig.savefig(os.path.join(fig_dir, "fig1_regression_metrics_bar.pdf"))
    plt.close()
    
    # -------------------------------------------------------------
    # Figure 2: Training Time and Computational Overhead Comparison
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    time_means = [results_dict[m]["runtime_sec_mean"] for m in models]
    time_stds = [results_dict[m]["runtime_sec_std"] for m in models]
    
    bars = ax.bar(labels, time_means, yerr=time_stds, capsize=6, color=["#95A5A6", "#3498DB", "#9B59B6"], edgecolor="black", alpha=0.85)
    ax.set_title(f"Computational Training Overhead per Seeded Run ({dataset_name.upper()})", fontweight="bold")
    ax.set_ylabel("Training Time (seconds)", fontweight="bold")
    
    for bar, mean in zip(bars, time_means):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                f"{mean:.2f}s", ha='center', va='bottom', fontweight='bold')
                
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_training_time_comparison.png"), dpi=300)
    fig.savefig(os.path.join(fig_dir, "fig2_training_time_comparison.pdf"))
    plt.close()
    
    # -------------------------------------------------------------
    # Figure 3: Absolute Residual Distribution with Wilcoxon Hypothesis Testing
    # -------------------------------------------------------------
    if "iterative" in errors_dict and "solver" in errors_dict:
        fig, ax = plt.subplots(figsize=(8, 5))
        plot_data = [errors_dict["iterative"], errors_dict["solver"]]
        plot_labels = ["Iterative Feedback\n(RegHD)", "Closed-Form Solver\n(FLASH-style)"]
        
        sns.boxplot(
            data=plot_data,
            ax=ax,
            width=0.4,
            palette=["#F39C12", "#2ECC71"],
            boxprops=dict(alpha=0.7),
        )
        sns.stripplot(
            data=plot_data, ax=ax, size=3, jitter=0.2, color="black", alpha=0.25
        )

        # Explicitly set tick locations before assigning labels to eliminate UserWarning
        ax.set_xticks(range(len(plot_labels)))
        ax.set_xticklabels(plot_labels, fontweight="bold")
        ax.set_ylabel("Absolute Prediction Residuals (|y_true - y_pred|)", fontweight="bold")
        
        # Annotate Wilcoxon signed-rank test results
        if wilcoxon_res:
            p_val = wilcoxon_res["p_value"]
            w_stat = wilcoxon_res["statistic"]
            sig_text = f"Wilcoxon Signed-Rank Test: W = {w_stat:.1f}\np = {p_val:.4e} " + ("(Significant: p < 0.05)" if p_val < 0.05 else "(Not Significant)")
            
            y_max = max(np.max(errors_dict["iterative"]), np.max(errors_dict["solver"]))
            ax.plot([0, 0, 1, 1], [y_max * 1.02, y_max * 1.05, y_max * 1.05, y_max * 1.02], lw=1.5, c='k')
            ax.text(0.5, y_max * 1.07, sig_text, ha='center', va='bottom', color='#C0392B' if p_val < 0.05 else '#2C3E50', fontweight='bold')
            ax.set_ylim(top=y_max * 1.25)
            
        ax.set_title(f"RO3: Statistical Error Distribution and Hypothesis Testing ({dataset_name.upper()})", fontweight="bold")
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig3_wilcoxon_residual_distributions.png"), dpi=300)
        fig.savefig(os.path.join(fig_dir, "fig3_wilcoxon_residual_distributions.pdf"))
        plt.close()
        
    # -------------------------------------------------------------
    # Figure 4: Parity Plots (Ground Truth vs. Predicted Property)
    # -------------------------------------------------------------
    comp_models = [m for m in ["iterative", "solver"] if m in last_runs_dict]
    if comp_models:
        fig, axes = plt.subplots(1, len(comp_models), figsize=(6 * len(comp_models), 5), sharey=True)
        if len(comp_models) == 1:
            axes = [axes]
            
        for ax, m_key in zip(axes, comp_models):
            y_t = last_runs_dict[m_key]["y_true"]
            y_p = last_runs_dict[m_key]["y_pred"]
            
            ax.scatter(y_t, y_p, alpha=0.6, edgecolors='k', c="#3498DB" if m_key == "solver" else "#E67E22", s=40)
            
            # Reference line y = x
            min_val = min(np.min(y_t), np.min(y_p))
            max_val = max(np.max(y_t), np.max(y_p))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label="Ideal Fit (y = x)")
            
            ax.set_title(f"{model_labels[m_key].replace(chr(10), ' ')}", fontweight="bold")
            ax.set_xlabel("True Measured Property", fontweight="bold")
            if ax == axes[0]:
                ax.set_ylabel("Predicted Property", fontweight="bold")
            ax.legend(loc="upper left")
            
        plt.suptitle(f"Parity Plots: Ground Truth vs. Predicted on Test Molecules ({dataset_name.upper()})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig4_parity_scatter_plots.png"), dpi=300)
        fig.savefig(os.path.join(fig_dir, "fig4_parity_scatter_plots.pdf"))
        plt.close()


# =====================================================================
# 5. Main Benchmark Execution Flow
# =====================================================================
def main():
    args = parse_args()
    
    # Create timestamped output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = os.path.join(args.output_dir, "phase1", f"{args.dataset}_{timestamp}")
    fig_output_dir = os.path.join(args.output_dir, "figures", "phase1", timestamp)
    
    os.makedirs(run_output_dir, exist_ok=True)
    os.makedirs(fig_output_dir, exist_ok=True)
    
    print("=" * 70)
    print("PHASE 1: CLASSICAL HDC DECODER BENCHMARKING (FIXED SMILES ENCODER)")
    print(f"   Target Dataset  : {args.dataset.upper()}")
    print(f"   Split Method    : SCAFFOLD SPLIT (80% Train / 10% Valid / 10% Test)")
    print(f"   Encoder Model   : MoleHD SMILES 1D N-Gram (Dim: {args.dim}, Gram: {args.gramsize})")
    print(f"   Decoders Tested : Core-Algebraic (Baseline), Iterative (RegHD), Solver (FLASH)")
    print(f"   Iterations      : {args.iterations} Seeded Runs")
    print("=" * 70)
    
    # 1. Load and clean molecular dataset
    smiles_list, targets = load_and_clean_dataset(args.dataset, data_dir=args.data_dir)
    print(f"\nClean dataset loaded. Total valid molecules: {len(smiles_list)}")
    
    # 2. Encode molecules using fixed 1D SMILES encoder
    print("Encoding molecules with MoleHDSMILESEncoder...")
    encoder = MoleHDSMILESEncoder(dim=args.dim, gramsize=args.gramsize, random_state=42)
    data_HV = encoder.encode(smiles_list)
    print(f"SMILES Encoding complete. Hypervector Matrix: {data_HV.shape}\n")
    
    # 3. Evaluate the three decoder paradigms
    models_to_run = ["core_algebraic", "iterative", "solver"]
    results_dict = {}
    errors_dict = {}
    last_runs_dict = {}
    
    for model_key in models_to_run:
        summary, all_errors, last_run, _ = run_phase1_model(
            model_key, smiles_list, targets, data_HV, args.iterations
        )
        results_dict[model_key] = summary
        errors_dict[model_key] = all_errors
        last_runs_dict[model_key] = last_run
        
        print("\n" + format_metrics_summary(summary, model_name=model_key.upper(), dataset_name=args.dataset.upper()) + "\n")
        
    # 4. Statistical Hypothesis Testing (RO3: Wilcoxon Signed-Rank Test)
    wilcoxon_res = None
    if "solver" in errors_dict and "iterative" in errors_dict:
        print("=" * 70)
        print("STATISTICAL HYPOTHESIS TESTING (RO3: Wilcoxon Signed-Rank Test)")
        print("-" * 70)
        wilcoxon_res = compute_wilcoxon_signed_rank(
            errors_dict["solver"], errors_dict["iterative"], alternative="less"
        )
        print(f"   Wilcoxon W Statistic : {wilcoxon_res['statistic']:.4f}")
        print(f"   Asymptotic p-value   : {wilcoxon_res['p_value']:.4e}")
        print(f"   Significant (p < 0.05): {wilcoxon_res['significant_at_0_05']}")
        results_dict["hypothesis_test_solver_vs_iterative"] = wilcoxon_res
        print("=" * 70 + "\n")
        
    # 5. Generate and save publication-quality evaluation figures
    print(f"Generating comprehensive evaluation figures into: {fig_output_dir}...")
    plot_phase1_evaluations(results_dict, errors_dict, last_runs_dict, wilcoxon_res, fig_output_dir, args.dataset)
    print("All 4 Figures (Bar, Training Time, Wilcoxon Boxplot, Parity Plots) saved successfully.")
    
    # 6. Save structured metrics JSON
    json_path = os.path.join(run_output_dir, "phase1_decoders_benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(results_dict, f, indent=4, cls=NpEncoder)
    print(f"Metrics JSON saved to: {json_path}\n")


if __name__ == "__main__":
    main()