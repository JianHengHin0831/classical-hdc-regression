import os
import time
import json
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import (
    ensure_project_imports,
    setup_publication_style,
    NpEncoder,
    find_config_file,
    get_model_hyperparams,
    prepare_and_split_data,
    plot_dual_bar_comparison,
    plot_bar_comparison,
)

# Ensure imports from the root src directory work when executing from experiments/
ensure_project_imports()

from src.utils.dataset import load_and_clean_dataset
from src.utils.metrics import (
    calculate_regression_metrics,
    aggregate_seeded_runs,
    compute_wilcoxon_signed_rank,
    holm_bonferroni_correction,
    format_metrics_summary
)
from src.encoders.smiles_encoder import MoleHDSMILESEncoder
from src.models.core_algebraic import CoreAlgebraicHDRegressor
from src.models.iterative_based import IterativeFeedbackHDRegressor
from src.models.solver_based import ClosedFormSolverHDRegressor


# =====================================================================
# 1. Argument Parser
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1: Multi-Dataset HDC Decoder Benchmarking and Statistical Verification."
    )
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML configuration file containing optimal hyperparameters.")
    parser.add_argument("--datasets", nargs="+", default=["esol", "freesolv", "lipophilicity"],
                        help="List of benchmark datasets to evaluate.")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory containing benchmark datasets.")
    parser.add_argument("--dim", type=int, default=None,
                        help="Global hypervector dimensionality. If None, loaded from config.")
    parser.add_argument("--gramsize", type=int, default=3,
                        help="N-gram window size for 1D SMILES encoder.")
    parser.add_argument("--iterations", type=int, default=10,
                        help="Number of seeded cross-validation runs (n >= 5).")
    parser.add_argument("--enable_significance", dest="enable_significance", action="store_true",
                        help="Enable seed-level Wilcoxon tests and Holm-Bonferroni correction across datasets.")
    parser.add_argument("--disable_significance", dest="enable_significance", action="store_false",
                        help="Disable significance analysis (enabled by default).")
    parser.set_defaults(enable_significance=True)
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Root directory for saving evaluation results and figures.")
    return parser.parse_args()


# =====================================================================
# 2. Model Benchmark Execution Engine
# =====================================================================
def run_phase1_model(model_key, smiles_list, targets, data_HV, iterations, model_cfg=None):
    metrics_history = []
    seed_mae_values = []
    last_run_data = {}
    
    print(f"\n--- Running Paradigm: {model_key.upper()} ({iterations} Seeded Runs) ---")
    if model_cfg:
        print(f"Hyperparameters: {model_cfg}")
        
    for run_idx in range(iterations):
        seed = 42 + run_idx * 100
        np.random.seed(seed)
        
        # 1. Unified split + scaling + normalization
        prepared = prepare_and_split_data(
            smiles_list,
            targets,
            data_HV,
            seed=seed,
            apply_l2_norm=True,
        )
        X_tr_scaled = prepared['X_tr_scaled']
        X_val_scaled = prepared['X_val_scaled']
        X_te_scaled = prepared['X_te_scaled']
        y_tr_scaled = prepared['y_tr_scaled']
        y_val_scaled = prepared['y_val_scaled']
        y_te_scaled_true = prepared['y_te_scaled']
        y_scaler = prepared['y_scaler']
        
        # 4. Model Training
        start_time = time.time()
        
        if model_key == "core_algebraic":
            k_levels = model_cfg.get("num_levels", 100) if model_cfg else 100
            # Backward compatibility for phase1 sweep exports that use "binarize".
            bin_mem = (
                model_cfg.get("binarize_memory", model_cfg.get("binarize", True))
                if model_cfg else True
            )
            model = CoreAlgebraicHDRegressor(num_levels=k_levels, binarize_memory=bin_mem, seed=seed)
            model.fit(X_tr_scaled, y_tr_scaled)
            
        elif model_key == "iterative":
            n_models = model_cfg.get("num_models", 4) if model_cfg else 4
            lr = model_cfg.get("learning_rate", 0.005) if model_cfg else 0.005
            c_lr = model_cfg.get("cluster_lr", lr * 10) if model_cfg else 0.05
            n_epochs = model_cfg.get("epochs", 100) if model_cfg else 100
            model = IterativeFeedbackHDRegressor(
                num_models=n_models, learning_rate=lr, cluster_lr=c_lr, epochs=n_epochs
            )
            model.fit(X_tr_scaled, y_tr_scaled)
            
        elif model_key == "solver":
            if model_cfg and "l2_reg" in model_cfg:
                model = ClosedFormSolverHDRegressor(l2_reg=model_cfg["l2_reg"])
                model.fit(X_tr_scaled, y_tr_scaled)
            else:
                model = ClosedFormSolverHDRegressor()
                model.tune_lambda(X_tr_scaled, y_tr_scaled, X_val_scaled, y_val_scaled)
                
        train_time = time.time() - start_time
        
        # 5. Prediction and Inversion
        y_pred_scaled = model.predict(X_te_scaled)
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_te_true = prepared['y_te_original']
        
        # 6. Metrics Logging per Seed Run
        run_metrics = calculate_regression_metrics(y_te_true, y_pred)
        run_metrics["runtime_sec"] = float(train_time)
        metrics_history.append(run_metrics)
        seed_mae_values.append(run_metrics["mae"])
        
        print(f"  [Run {run_idx+1:02d}] R2: {run_metrics['r2']:7.4f} | "
              f"RMSE: {run_metrics['rmse']:7.4f} | "
              f"MAE: {run_metrics['mae']:7.4f} | "
              f"Time: {train_time:5.2f}s")
              
        if run_idx == iterations - 1:
            last_run_data = {"y_true": y_te_true, "y_pred": y_pred}
            
    summary = aggregate_seeded_runs(metrics_history)

    return summary, np.array(seed_mae_values, dtype=np.float64), last_run_data, metrics_history

# =====================================================================
# 4. Multi-Dataset Academic Plotting
# =====================================================================
def plot_multi_dataset_evaluations(all_results, fig_dir):
    setup_publication_style()
    
    datasets = [d for d in all_results.keys() if isinstance(all_results[d], dict) and "models" in all_results[d]]
    models = ["core_algebraic", "iterative", "solver"]
    model_labels = {
        "core_algebraic": "Core Algebraic",
        "iterative": "Iterative Feedback",
        "solver": "Closed-Form Solver"
    }
    
    plot_rows = []
    for d in datasets:
        for m in models:
            if m in all_results[d]["models"]:
                m_data = all_results[d]["models"][m]
                
                r2_m = m_data.get("r2_mean", m_data.get("r2", {}).get("mean", 0.0))
                r2_s = m_data.get("r2_std", m_data.get("r2", {}).get("std", 0.0))
                rmse_m = m_data.get("rmse_mean", m_data.get("rmse", {}).get("mean", 0.0))
                rmse_s = m_data.get("rmse_std", m_data.get("rmse", {}).get("std", 0.0))
                t_m = m_data.get("runtime_sec_mean", m_data.get("runtime_sec", {}).get("mean", 0.0))
                t_s = m_data.get("runtime_sec_std", m_data.get("runtime_sec", {}).get("std", 0.0))

                plot_rows.append({
                    "Dataset": d.upper(),
                    "Model": model_labels[m],
                    "R2_mean": float(r2_m),
                    "R2_std": float(r2_s),
                    "RMSE_mean": float(rmse_m),
                    "RMSE_std": float(rmse_s),
                    "Time_mean": float(t_m),
                    "Time_std": float(t_s)
                })

    df_plot = pd.DataFrame(plot_rows)
    
    # -------------------------------------------------------------
    # Figure 1: Cross-Dataset Performance Summary (R2 and RMSE)
    # -------------------------------------------------------------
    plot_dual_bar_comparison(
        df_plot,
        "Dataset",
        "Model",
        y_cols=["R2_mean", "RMSE_mean"],
        titles=["(a) Predictive Accuracy (R2 Score)", "(b) Residual Error (RMSE)"],
        ylabels=["Mean R2 Score", "Mean RMSE"],
        palette="Set2",
        figsize=(15, 5.5),
        edgecolor="k",
        add_labels=True,
        ylims=[(-0.5, 0.8), None],
        suptitle="Phase 1: Multi-Dataset HDC Decoder Benchmarking (Scaffold Split)",
        output_path=os.path.join(fig_dir, "fig1_multi_dataset_performance"),
    )
    
    # -------------------------------------------------------------
    # Figure 2: Computational Training Overhead Comparison
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_plot,
        "Dataset",
        "Time_mean",
        "Model",
        title="Computational Training Overhead per Seeded Run Across Datasets",
        ylabel="Mean Training Time (seconds)",
        xlabel="Benchmark Dataset",
        figsize=(10, 5.5),
        edgecolor="k",
        add_labels=True,
        label_format=".2f",
        output_path=os.path.join(fig_dir, "fig2_training_time_comparison"),
    )


def plot_significance_conclusion(dataset_wilcoxon_records, holm_pkg, fig_dir, enabled=True, alpha=0.05):
    """Figure 3: Statistical significance conclusion (raw vs Holm-corrected p-values)."""
    setup_publication_style()
    os.makedirs(fig_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    if not enabled:
        ax.axis("off")
        ax.text(
            0.5,
            0.55,
            "Significance analysis is disabled",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
        )
        ax.text(
            0.5,
            0.42,
            "Run with --enable_significance to generate statistical conclusion.",
            ha="center",
            va="center",
            fontsize=11,
        )
        fig.suptitle("Figure 3: Statistical Significance Summary", fontweight="bold", fontsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig3_significance_summary.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    if not dataset_wilcoxon_records or holm_pkg is None:
        ax.axis("off")
        ax.text(
            0.5,
            0.52,
            "No valid paired Wilcoxon records available",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
        )
        fig.suptitle("Figure 3: Statistical Significance Summary", fontweight="bold", fontsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig3_significance_summary.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    datasets = [rec["dataset"].upper() for rec in dataset_wilcoxon_records]
    raw_p = np.array(holm_pkg["raw_p_values"], dtype=np.float64)
    holm_p = np.array(holm_pkg["adjusted_p_values"], dtype=np.float64)
    reject = np.array(holm_pkg["reject_flags"], dtype=bool)

    x = np.arange(len(datasets))
    width = 0.36

    bars_raw = ax.bar(x - width / 2, raw_p, width=width, label="Raw p-value", edgecolor="k", alpha=0.9)
    bars_holm = ax.bar(x + width / 2, holm_p, width=width, label="Holm-adjusted p-value", edgecolor="k", alpha=0.9)

    for idx, flag in enumerate(reject):
        if flag:
            ax.text(x[idx], max(raw_p[idx], holm_p[idx]) + 0.01, "sig", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.axhline(alpha, color="red", linestyle="--", linewidth=1.5, label=f"alpha = {alpha:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("p-value")
    ax.set_xlabel("Dataset")
    ax.set_ylim(0.0, max(1.0, float(np.max(np.r_[raw_p, holm_p]) * 1.15)))
    ax.legend()

    final_significant = bool(holm_pkg["any_significant"])
    conclusion = "SIGNIFICANT" if final_significant else "NOT SIGNIFICANT"
    fig.suptitle(
        f"Figure 3: Statistical Significance Summary (Conclusion: {conclusion})",
        fontweight="bold",
        fontsize=14,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_significance_summary.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    
# =====================================================================
# 5. Main Execution Flow
# =====================================================================
def main():
    args = parse_args()
    
    config, loaded_config_path = find_config_file(args.config, phase="phase1", 
                                                   script_dir=os.path.dirname(os.path.abspath(__file__)))
    if loaded_config_path:
        print(f"Loaded hyperparameter configuration from: {loaded_config_path}")
    else:
        print("No configuration file found in configs/. Using default fallback parameters.")
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, "phase1", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("PHASE 1: MULTI-DATASET HDC DECODER BENCHMARKING")
    print(f"   Target Datasets : {[d.upper() for d in args.datasets]}")
    print(f"   Split Method    : SCAFFOLD SPLIT (80% Train / 10% Valid / 10% Test)")
    print(f"   Iterations      : {args.iterations} Seeded Runs per Dataset")
    print(f"   Significance    : {'ENABLED' if args.enable_significance else 'DISABLED'}")
    print(f"   Output Directory: {output_dir}")
    print("=" * 70)

    all_benchmark_results = {}
    dataset_wilcoxon_records = []
    holm_pkg = None
    
    models_to_run = ["core_algebraic", "iterative", "solver"]
    
    for dataset in args.datasets:
        dataset_key = dataset.lower().strip()
        print(f"\n=======================================================")
        print(f"BENCHMARKING DATASET: {dataset_key.upper()}")
        print(f"=======================================================")
        
        smiles_list, targets = load_and_clean_dataset(dataset_key, data_dir=args.data_dir)
        print(f"Clean dataset loaded. Total valid molecules: {len(smiles_list)}")
        
        dataset_results = {"models": {}, "wilcoxon_test": None}
        dataset_seed_mae = {}
        last_runs_dict = {}
        
        for model_key in models_to_run:
            m_cfg = get_model_hyperparams(config, dataset_key, model_key)
            
            # Resolve dimension
            if args.dim is not None:
                model_dim = args.dim
            elif m_cfg and "dim" in m_cfg:
                model_dim = int(m_cfg["dim"])
            else:
                model_dim = 512
                
            print(f"\nEncoding molecules for {model_key.upper()} on {dataset_key.upper()} (Dim: {model_dim}, Gram: {args.gramsize})...")
            encoder = MoleHDSMILESEncoder(dim=model_dim, gramsize=args.gramsize, random_state=42)
            data_HV = encoder.encode(smiles_list)
            
            summary, seed_mae, last_run, _ = run_phase1_model(
                model_key, smiles_list, targets, data_HV, args.iterations, model_cfg=m_cfg
            )
            
            dataset_results["models"][model_key] = summary
            dataset_seed_mae[model_key] = seed_mae
            last_runs_dict[model_key] = last_run
                
            print("\n" + format_metrics_summary(summary, model_name=model_key.upper(), dataset_name=dataset_key.upper()) + "\n")
            
        # Individual dataset Wilcoxon test using seed-level paired MAE values.
        if args.enable_significance and "solver" in dataset_seed_mae and "iterative" in dataset_seed_mae:
            print(f"--- Statistical Hypothesis Testing for {dataset_key.upper()} ---")
            dataset_wilcoxon = compute_wilcoxon_signed_rank(
                dataset_seed_mae["solver"], dataset_seed_mae["iterative"], alternative="two-sided"
            )
            print(f"   Wilcoxon W Statistic : {dataset_wilcoxon['statistic']:.4f}")
            print(f"   p-value              : {dataset_wilcoxon['p_value']:.4e}")
            print(f"   Significant (p < 0.05): {dataset_wilcoxon['significant_at_0_05']}\n")
            dataset_results["wilcoxon_test"] = dataset_wilcoxon
            dataset_wilcoxon_records.append({
                "dataset": dataset_key,
                "p_value": float(dataset_wilcoxon["p_value"]),
                "statistic": float(dataset_wilcoxon["statistic"]),
            })
            
        all_benchmark_results[dataset_key] = dataset_results

    # Family-wise correction and final significance conclusion across datasets.
    if args.enable_significance and dataset_wilcoxon_records:
        raw_pvals = [r["p_value"] for r in dataset_wilcoxon_records]
        holm_pkg = holm_bonferroni_correction(raw_pvals, alpha=0.05)

        for i, rec in enumerate(dataset_wilcoxon_records):
            ds = rec["dataset"]
            all_benchmark_results[ds]["wilcoxon_test"]["adjusted_p_value_holm"] = holm_pkg["adjusted_p_values"][i]
            all_benchmark_results[ds]["wilcoxon_test"]["significant_holm_0_05"] = holm_pkg["reject_flags"][i]

        final_significant = bool(holm_pkg["any_significant"])
        all_benchmark_results["wilcoxon_multiple_comparison"] = {
            "method": "Holm-Bonferroni",
            "alpha": 0.05,
            "datasets": [r["dataset"] for r in dataset_wilcoxon_records],
            "raw_p_values": holm_pkg["raw_p_values"],
            "adjusted_p_values": holm_pkg["adjusted_p_values"],
            "significant_flags": holm_pkg["reject_flags"],
            "final_significant": final_significant,
            "criterion": "At least one dataset remains significant after Holm-Bonferroni correction.",
        }

        print("=" * 70)
        print("FINAL STATISTICAL CONCLUSION (SEED-LEVEL WILCOXON + HOLM CORRECTION)")
        print("-" * 70)
        for i, rec in enumerate(dataset_wilcoxon_records):
            print(
                f"   {rec['dataset'].upper():<15} raw p={holm_pkg['raw_p_values'][i]:.4e} | "
                f"Holm p={holm_pkg['adjusted_p_values'][i]:.4e} | "
                f"Significant={holm_pkg['reject_flags'][i]}"
            )
        print(f"   FINAL SIGNIFICANT (Holm, alpha=0.05): {final_significant}")
        print("=" * 70 + "\n")
    elif args.enable_significance:
        print("Significance testing enabled, but no valid paired records were produced; skipping Holm correction.")

    # Generate summary figures
    print(f"Generating consolidated multi-dataset figures into: {output_dir}...")
    plot_multi_dataset_evaluations(all_benchmark_results, output_dir)
    plot_significance_conclusion(
        dataset_wilcoxon_records,
        holm_pkg,
        output_dir,
        enabled=args.enable_significance,
        alpha=0.05,
    )
    print("Multi-dataset performance bar plots and training time comparison saved.")

    # Save comprehensive results JSON
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(all_benchmark_results, f, indent=4, cls=NpEncoder)
    print(f"\nFinal structured benchmark results saved to: {json_path}\n")


if __name__ == "__main__":
    main()
