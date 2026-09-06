import os
import sys
import time
import json
import argparse
import yaml
from datetime import datetime
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd

from utils import (
    ensure_project_imports,
    setup_publication_style,
    NpEncoder,
    prepare_and_split_data,
    plot_dual_bar_comparison,
    plot_bar_comparison,
    plot_wilcoxon_residual_distribution,
    plot_parity_panels,
)

# Ensure imports from the project root directory
ensure_project_imports()

from src.utils.dataset import load_and_clean_dataset
from src.utils.metrics import (
    calculate_regression_metrics,
    aggregate_seeded_runs,
    compute_wilcoxon_signed_rank,
    format_metrics_summary
)
from src.encoders.smiles_encoder import MoleHDSMILESEncoder
from src.encoders.advanced_encoder import AdvancedGraphEncoder
from src.models.iterative_based import IterativeFeedbackHDRegressor


# =====================================================================
# 1. Global Plotting Style (IEEE / ACM Publication Ready)
# =====================================================================
setup_publication_style()


# =====================================================================
# 2. Argument Parser & Config Loaders
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Cross-Paradigm Transferability Benchmark: Evaluating HDF with Iterative Feedback Decoder."
    )
    parser.add_argument("--datasets", nargs="+", default=["esol", "freesolv", "lipophilicity"],
                        help="Benchmark datasets to evaluate.")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory containing benchmark datasets.")
    parser.add_argument("--iterations", type=int, default=5,
                        help="Number of independent seeded runs (n >= 5).")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Root directory for saving generalizability outputs.")
    return parser.parse_args()


def load_yaml_configs() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    p1_path = os.path.join(script_dir, "../configs/best_phase1_params.yaml")
    p2_path = os.path.join(script_dir, "../configs/best_phase2_params.yaml")
    
    if not os.path.exists(p1_path):
        raise FileNotFoundError(f"Missing Phase 1 config at: {p1_path}")
    if not os.path.exists(p2_path):
        raise FileNotFoundError(f"Missing Phase 2 config at: {p2_path}")
        
    with open(p1_path, "r", encoding="utf-8") as f:
        p1_cfg = yaml.safe_load(f)
    with open(p2_path, "r", encoding="utf-8") as f:
        p2_cfg = yaml.safe_load(f)
        
    return p1_cfg, p2_cfg


# =====================================================================
# 3. Model Benchmark Execution Routine
# =====================================================================
def evaluate_transfer_pipeline(
    encoder_name: str,
    data_HV: np.ndarray,
    smiles_list: list,
    targets: np.ndarray,
    iter_params: Dict[str, Any],
    iterations: int
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    metrics_history = []
    all_runs_raw_preds = []
    all_runs_std_preds = []
    y_te_true_saved = None
    y_te_scaled_true_saved = None
    last_run_data = {}
    
    n_models = int(iter_params.get("num_models", 4))
    lr = float(iter_params.get("learning_rate", 0.05))
    c_lr = float(iter_params.get("cluster_lr", lr * 10))
    n_epochs = int(iter_params.get("epochs", 100))
    
    print(f"\n--- Running: {encoder_name} + ITERATIVE FEEDBACK (K={n_models}, lr={lr}, epochs={n_epochs}) ---")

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
        
        # 4. Train Iterative Feedback Model
        start_train = time.time()
        model = IterativeFeedbackHDRegressor(
            num_models=n_models,
            learning_rate=lr,
            cluster_lr=c_lr,
            epochs=n_epochs
        )
        model.fit(X_tr_scaled, y_tr_scaled)
        train_time = time.time() - start_train
        
        # 5. Measure Pure Inference Latency on Test Partition
        start_infer = time.time()
        y_pred_scaled = model.predict(X_te_scaled)
        infer_time = time.time() - start_infer
        
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_te_true = prepared['y_te_original']
        
        all_runs_raw_preds.append(y_pred)
        all_runs_std_preds.append(y_pred_scaled)
        y_te_true_saved = y_te_true
        y_te_scaled_true_saved = y_te_scaled_true
        
        # 6. Metrics Recording per Seed
        run_metrics = calculate_regression_metrics(y_te_true, y_pred)
        run_metrics["runtime_sec"] = float(train_time)
        run_metrics["infer_time_ms"] = float(infer_time * 1000.0)
        run_metrics["infer_per_mol_ms"] = float((infer_time * 1000.0) / len(prepared['y_te_original']))
        metrics_history.append(run_metrics)
        
        print(f"  [Run {run_idx+1:02d}] R2: {run_metrics['r2']:7.4f} | "
              f"RMSE: {run_metrics['rmse']:7.4f} | "
              f"MAE: {run_metrics['mae']:7.4f} | "
              f"Train: {train_time:5.2f}s | "
              f"Infer: {infer_time * 1000.0:6.2f}ms")
              
        if run_idx == iterations - 1:
            last_run_data = {"y_true": y_te_true, "y_pred": y_pred}
            
    summary = aggregate_seeded_runs(metrics_history)
    
    # Compute true independent residuals across seeds
    mean_raw_pred = np.mean(all_runs_raw_preds, axis=0)
    mean_std_pred = np.mean(all_runs_std_preds, axis=0)
    independent_raw_errors = np.abs(y_te_true_saved - mean_raw_pred)
    independent_std_errors = np.abs(y_te_scaled_true_saved - mean_std_pred)
    
    return summary, independent_raw_errors, independent_std_errors, last_run_data


# =====================================================================
# 4. Academic Plotting Module
# =====================================================================
def plot_transfer_evaluations(
    all_results: Dict[str, Any],
    pooled_wilcoxon: Optional[Dict[str, Any]],
    last_runs_master: Dict[str, Any],
    fig_dir: str
):
    datasets = [d for d in all_results.keys() if isinstance(all_results[d], dict) and "encoders" in all_results[d]]
    encoders = ["SMILES_1D", "Advanced_HDF"]
    encoder_labels = {
        "SMILES_1D": "1D SMILES + Iterative\n(Baseline)",
        "Advanced_HDF": "Advanced HDF + Iterative\n(Transferred HDF)"
    }
    
    plot_rows = []
    for d in datasets:
        for enc in encoders:
            if enc in all_results[d]["encoders"]:
                enc_data = all_results[d]["encoders"][enc]
                r2_m = enc_data.get("r2_mean", enc_data.get("r2", {}).get("mean", 0.0))
                r2_s = enc_data.get("r2_std", enc_data.get("r2", {}).get("std", 0.0))
                rmse_m = enc_data.get("rmse_mean", enc_data.get("rmse", {}).get("mean", 0.0))
                rmse_s = enc_data.get("rmse_std", enc_data.get("rmse", {}).get("std", 0.0))
                mae_m = enc_data.get("mae_mean", enc_data.get("mae", {}).get("mean", 0.0))
                mae_s = enc_data.get("mae_std", enc_data.get("mae", {}).get("std", 0.0))
                t_train = enc_data.get("runtime_sec_mean", enc_data.get("runtime_sec", {}).get("mean", 0.0))
                t_infer = enc_data.get("infer_time_ms_mean", enc_data.get("infer_time_ms", {}).get("mean", 0.0))
                t_enc = enc_data.get("encoding_time_sec", 0.0)

                plot_rows.append({
                    "Dataset": d.upper(),
                    "Encoder": encoder_labels[enc],
                    "R2_mean": float(r2_m),
                    "R2_std": float(r2_s),
                    "RMSE_mean": float(rmse_m),
                    "RMSE_std": float(rmse_s),
                    "MAE_mean": float(mae_m),
                    "MAE_std": float(mae_s),
                    "Encoding_Time": float(t_enc),
                    "Train_Time": float(t_train),
                    "Infer_Time_ms": float(t_infer)
                })

    df_plot = pd.DataFrame(plot_rows)
    
    # -------------------------------------------------------------
    # Figure 1: Generalization Accuracy (R2 and RMSE)
    # -------------------------------------------------------------
    plot_dual_bar_comparison(
        df_plot,
        "Dataset",
        "Encoder",
        y_cols=["R2_mean", "RMSE_mean"],
        titles=[
            "(a) Predictive Accuracy on Iterative Feedback (R2 Score)",
            "(b) Residual Error on Iterative Feedback (RMSE)",
        ],
        ylabels=["Mean R2 Score (Higher is Better)", "Mean RMSE (Lower is Better)"],
        figsize=(14, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".3f",
        ylims=[(0.0, max(0.85, df_plot["R2_mean"].max() * 1.15)), None],
        suptitle="Cross-Paradigm Transferability: Generalization of HDF on Iterative Feedback (RegHD)",
        output_path=os.path.join(fig_dir, "fig1_iterative_encoder_transfer_r2_rmse"),
    )

    # -------------------------------------------------------------
    # Figure 2: Model Training Overhead (Seconds)
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_plot,
        "Dataset",
        "Train_Time",
        "Encoder",
        title="Training Overhead: Iterative Feedback with SMILES vs. Transferred HDF",
        ylabel="Mean Training Time (seconds)",
        xlabel="Benchmark Dataset",
        figsize=(10, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".2f",
        output_path=os.path.join(fig_dir, "fig2_iterative_transfer_training_time"),
    )

    # -------------------------------------------------------------
    # Figure 3: Inference Latency (Milliseconds)
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_plot,
        "Dataset",
        "Infer_Time_ms",
        "Encoder",
        title="Inference Latency: Iterative Feedback per Test Partition (Pure CPU)",
        ylabel="Mean Inference Latency (milliseconds)",
        xlabel="Benchmark Dataset",
        figsize=(10, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".2f",
        output_path=os.path.join(fig_dir, "fig3_iterative_transfer_inference_latency"),
    )

    # -------------------------------------------------------------
    # Figure 4: Pooled Standardized Residuals & Wilcoxon Test
    # -------------------------------------------------------------
    if pooled_wilcoxon:
        plot_wilcoxon_residual_distribution(
            pooled_wilcoxon["smiles_errors"],
            pooled_wilcoxon["hdf_errors"],
            labels=["1D SMILES + Iterative\n(Baseline)", "Advanced HDF + Iterative\n(Transferred HDF)"],
            title="RO3: Global Hypothesis Testing on Cross-Paradigm Transferability",
            ylabel="Standardized Absolute Residuals (|z_true - z_pred|)",
            test_result=pooled_wilcoxon["test_result"],
            test_description="Pooled Wilcoxon Signed-Rank Test (HDF vs SMILES on Iterative):",
            output_path=os.path.join(fig_dir, "fig4_iterative_transfer_wilcoxon"),
        )

    # -------------------------------------------------------------
    # Figure 5: Parity Plots
    # -------------------------------------------------------------
    target_d = datasets[0] if datasets else None
    if target_d and target_d in last_runs_master:
        d_runs = last_runs_master[target_d]
        active_encs = [enc for enc in encoders if enc in d_runs]
        
        if active_encs:
            panel_colors = {
                "Advanced_HDF": "#E67E22",
                "SMILES_1D": "#95A5A6",
            }
            panels = []
            for enc_key in active_encs:
                panels.append({
                    "y_true": d_runs[enc_key]["y_true"],
                    "y_pred": d_runs[enc_key]["y_pred"],
                    "title": encoder_labels[enc_key].replace(chr(10), " "),
                    "color": panel_colors.get(enc_key, "#95A5A6"),
                })

            plot_parity_panels(
                panels,
                suptitle=f"Parity Plots: Iterative Transfer Fit on {target_d.upper()} Test Partition",
                output_path=os.path.join(fig_dir, "fig5_iterative_transfer_parity_plots"),
                figsize_per_panel=(6, 5),
                point_size=40,
            )


# =====================================================================
# 5. Main Execution Flow
# =====================================================================
def main():
    args = parse_args()
    
    p1_config, p2_config = load_yaml_configs()
    print("Loaded best Phase 1 & Phase 2 configurations successfully.")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, "generalizability", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("STARTING CROSS-PARADIGM GENERALIZABILITY BENCHMARK")
    print("Evaluating Zero-Shot HDF Transfer to Iterative Feedback (RegHD)")
    print(f"   Target Datasets : {[d.upper() for d in args.datasets]}")
    print(f"   Split Method    : SCAFFOLD SPLIT (80% Train / 10% Valid / 10% Test)")
    print(f"   Iterations      : {args.iterations} Seeded Runs per Dataset")
    print(f"   Output Directory: {output_dir}")
    print("=" * 70)

    all_results = {}
    last_runs_master = {}
    pooled_std_errors = {"SMILES_1D": [], "Advanced_HDF": []}
    summary_table_rows = []

    for dataset in args.datasets:
        d_key = dataset.lower().strip()
        print(f"\n=======================================================")
        print(f"EVALUATING TRANSFERABILITY ON: {d_key.upper()}")
        print(f"=======================================================")
        
        smiles_list, targets = load_and_clean_dataset(d_key, data_dir=args.data_dir)
        print(f"Loaded {len(smiles_list)} valid molecules.")
        
        # Load configs
        d_p1 = p1_config.get(d_key, {}).get("iterative_feedback", {})
        d_p2 = p2_config.get(d_key, {})
        hdf_cfg = d_p2.get("best_advanced_hdf", {})
        smi_cfg = d_p2.get("best_smiles_1d", {})
        
        # In Phase 2, both encoders share the matched dimension
        matched_dim = int(hdf_cfg.get("dim", 2000))
        
        dataset_results = {"encoders": {}, "wilcoxon_test": None}
        dataset_raw_errors = {}
        last_runs_master[d_key] = {}
        
        # -------------------------------------------------------------
        # 1. Baseline: 1D SMILES + Iterative Feedback
        # -------------------------------------------------------------
        smi_gram = int(smi_cfg.get("gramsize", 3))
        print(f"\nEncoding with 1D SMILES (Dim: {matched_dim}, Gram: {smi_gram})...")
        t0_smi = time.time()
        smi_enc = MoleHDSMILESEncoder(dim=matched_dim, gramsize=smi_gram, random_state=42)
        data_HV_smi = smi_enc.encode(smiles_list)
        t_enc_smi = time.time() - t0_smi
        print(f"SMILES Encoded in {t_enc_smi:.2f}s. Shape: {data_HV_smi.shape}")
        
        sum_smi, raw_err_smi, std_err_smi, last_run_smi = evaluate_transfer_pipeline(
            encoder_name="SMILES_1D",
            data_HV=data_HV_smi,
            smiles_list=smiles_list,
            targets=targets,
            iter_params=d_p1,
            iterations=args.iterations
        )
        sum_smi["encoding_time_sec"] = float(t_enc_smi)
        dataset_results["encoders"]["SMILES_1D"] = sum_smi
        dataset_raw_errors["SMILES_1D"] = raw_err_smi
        pooled_std_errors["SMILES_1D"].extend(std_err_smi)
        last_runs_master[d_key]["SMILES_1D"] = last_run_smi
        
        print("\n" + format_metrics_summary(sum_smi, model_name="1D SMILES + ITERATIVE", dataset_name=d_key.upper()) + "\n")

        # -------------------------------------------------------------
        # 2. Transferred Representation: Advanced HDF + Iterative Feedback
        # -------------------------------------------------------------
        hdf_depth = int(hdf_cfg.get("depth", 3))
        hdf_sigma = float(hdf_cfg.get("sigma", 1.0))
        hdf_bonds = bool(hdf_cfg.get("use_bond_types", True))
        hdf_chiral = bool(hdf_cfg.get("use_chirality", True))
        
        print(f"Encoding with Transferred HDF (Dim: {matched_dim}, Depth: {hdf_depth}, Sigma: {hdf_sigma}, Bonds: {hdf_bonds}, Chirality: {hdf_chiral})...")
        t0_hdf = time.time()
        hdf_enc = AdvancedGraphEncoder(
            dim=matched_dim,
            depth=hdf_depth,
            sigma=hdf_sigma,
            seed=42,
            use_global_attributes=(hdf_sigma > 0.0),
            use_bond_types=hdf_bonds,
            use_chirality=hdf_chiral
        )
        data_HV_hdf = hdf_enc.encode(smiles_list)
        t_enc_hdf = time.time() - t0_hdf
        print(f"HDF Encoded in {t_enc_hdf:.2f}s. Shape: {data_HV_hdf.shape}")
        
        sum_hdf, raw_err_hdf, std_err_hdf, last_run_hdf = evaluate_transfer_pipeline(
            encoder_name="Advanced_HDF",
            data_HV=data_HV_hdf,
            smiles_list=smiles_list,
            targets=targets,
            iter_params=d_p1,
            iterations=args.iterations
        )
        sum_hdf["encoding_time_sec"] = float(t_enc_hdf)
        dataset_results["encoders"]["Advanced_HDF"] = sum_hdf
        dataset_raw_errors["Advanced_HDF"] = raw_err_hdf
        pooled_std_errors["Advanced_HDF"].extend(std_err_hdf)
        last_runs_master[d_key]["Advanced_HDF"] = last_run_hdf
        
        print("\n" + format_metrics_summary(sum_hdf, model_name="TRANSFERRED HDF + ITERATIVE", dataset_name=d_key.upper()) + "\n")

        # -------------------------------------------------------------
        # 3. Individual Dataset Wilcoxon Signed-Rank Test
        # -------------------------------------------------------------
        d_wilcoxon = compute_wilcoxon_signed_rank(
            dataset_raw_errors["Advanced_HDF"],
            dataset_raw_errors["SMILES_1D"],
            alternative="two-sided"
        )
        print(f"--- Statistical Transfer Test for {d_key.upper()} ---")
        print(f"   Wilcoxon W Statistic : {d_wilcoxon['statistic']:.4f}")
        print(f"   Asymptotic p-value   : {d_wilcoxon['p_value']:.4e}")
        print(f"   Significant (p < 0.05): {d_wilcoxon['significant_at_0_05']}\n")
        dataset_results["wilcoxon_test"] = d_wilcoxon
        
        all_results[d_key] = dataset_results
        
        # Record flat rows for CSV
        for enc_name, sum_data in [("SMILES_1D", sum_smi), ("Advanced_HDF", sum_hdf)]:
            summary_table_rows.append({
                "Dataset": d_key.upper(),
                "Encoder": enc_name,
                "Decoder": "Iterative Feedback",
                "Dim": matched_dim,
                "R2_mean": sum_data.get("r2_mean", 0.0),
                "R2_std": sum_data.get("r2_std", 0.0),
                "RMSE_mean": sum_data.get("rmse_mean", 0.0),
                "RMSE_std": sum_data.get("rmse_std", 0.0),
                "MAE_mean": sum_data.get("mae_mean", 0.0),
                "MAE_std": sum_data.get("mae_std", 0.0),
                "Encoding_Time_sec": sum_data.get("encoding_time_sec", 0.0),
                "Train_Time_sec": sum_data.get("runtime_sec_mean", 0.0),
                "Infer_Time_ms": sum_data.get("infer_time_ms_mean", 0.0)
            })

    # -------------------------------------------------------------
    # 4. Global Pooled Wilcoxon Test across All Datasets
    # -------------------------------------------------------------
    pooled_test_pkg = None
    if len(pooled_std_errors["Advanced_HDF"]) > 0 and len(pooled_std_errors["SMILES_1D"]) > 0:
        print("=" * 70)
        print("GLOBAL STATISTICAL TRANSFERABILITY TEST (POOLED STANDARDIZED RESIDUALS)")
        print("-" * 70)
        hdf_arr = np.array(pooled_std_errors["Advanced_HDF"])
        smi_arr = np.array(pooled_std_errors["SMILES_1D"])
        
        global_wilcoxon = compute_wilcoxon_signed_rank(hdf_arr, smi_arr, alternative="two-sided")
        print(f"   Total Independent Observations: {len(hdf_arr)}")
        print(f"   Global Wilcoxon Stat          : {global_wilcoxon['statistic']:.4f}")
        print(f"   Global p-value                : {global_wilcoxon['p_value']:.4e}")
        print(f"   Significant (p < 0.05)         : {global_wilcoxon['significant_at_0_05']}")
        print("=" * 70 + "\n")
        
        all_results["global_pooled_wilcoxon_test"] = global_wilcoxon
        pooled_test_pkg = {
            "hdf_errors": hdf_arr,
            "smiles_errors": smi_arr,
            "test_result": global_wilcoxon
        }

    # -------------------------------------------------------------
    # 5. Generate Figures
    # -------------------------------------------------------------
    print(f"Generating generalizability transfer figures into: {output_dir}...")
    plot_transfer_evaluations(all_results, pooled_test_pkg, last_runs_master, output_dir)
    print("All 5 figures generated successfully.")

    # -------------------------------------------------------------
    # 6. Save JSON and CSV
    # -------------------------------------------------------------
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4, cls=NpEncoder)
        
    csv_path = os.path.join(output_dir, "results.csv")
    pd.DataFrame(summary_table_rows).to_csv(csv_path, index=False)
    print(f"Structured results successfully saved to:\n  -> {json_path}\n  -> {csv_path}\n")


if __name__ == "__main__":
    main()