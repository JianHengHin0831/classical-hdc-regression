import os
import time
import json
import argparse
from datetime import datetime
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd

from utils import (
    ensure_project_imports,
    setup_publication_style,
    NpEncoder,
    find_config_file,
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
from src.models.solver_based import ClosedFormSolverHDRegressor


# =====================================================================
# 1. Global Plotting Style (IEEE / ACM Publication Ready)
# =====================================================================
setup_publication_style()


# =====================================================================
# 2. Argument Parser (Phase 2: Representation Comparison)
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2: Molecular Encoder Benchmarking (1D SMILES vs Advanced HDF Graph Encoder)."
    )
    # Decoder selection
    parser.add_argument("--decoder", type=str, default="solver", choices=["solver", "iterative"],
                        help="Decoder paradigm used for benchmarking: 'solver' (default, FLASH) or 'iterative' (RegHD).")

    # Configuration and directory paths
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML file with optimal Phase 2 hyperparameters.")
    parser.add_argument("--datasets", nargs="+", default=["esol", "freesolv", "lipophilicity"],
                        help="Benchmark datasets to evaluate.")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory containing dataset files.")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Root output directory.")

    # Encoder overrides (if None, loaded from best_phase2_params.yaml)
    parser.add_argument("--dim", type=int, default=None,
                        help="Hypervector dimensionality (D). If None, loaded from config.")
    parser.add_argument("--depth", type=int, default=None,
                        help="Message passing depth (L hops) for HDF. If None, loaded from config.")
    parser.add_argument("--sigma", type=float, default=None,
                        help="Continuous FPE bandwidth (sigma) for HDF. If None, loaded from config.")
    parser.add_argument("--use_bond_types", type=lambda x: str(x).lower() == 'true', default=None,
                        help="Whether to bind bond types in HDF (True/False). If None, loaded from config.")
    parser.add_argument("--use_chirality", type=lambda x: str(x).lower() == 'true', default=None,
                        help="Whether to encode chirality in HDF (True/False). If None, loaded from config.")
    parser.add_argument("--gramsize", type=int, default=None,
                        help="N-gram window size for 1D SMILES encoder. If None, loaded from config.")

    # Seeded runs
    parser.add_argument("--iterations", type=int, default=5,
                        help="Number of independent seeded runs (n >= 5).")
    return parser.parse_args()


# =====================================================================
# 3. Model Benchmark Execution Routine
# =====================================================================
def evaluate_encoder_pipeline(
    encoder_name: str,
    data_HV: np.ndarray,
    smiles_list: list,
    targets: np.ndarray,
    decoder_type: str,
    decoder_params: Dict[str, Any],
    iterations: int
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    metrics_history = []
    all_runs_raw_preds = []
    all_runs_std_preds = []
    y_te_true_saved = None
    y_te_scaled_true_saved = None
    last_run_data = {}
    
    print(f"\n--- Running Encoder: {encoder_name} | Decoder: {decoder_type.upper()} ({iterations} Seeded Runs) ---")
    if decoder_params:
        print(f"Decoder parameters: {decoder_params}")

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
        
        # 4. Measure Pure Decoder Training Latency
        start_train = time.time()
        
        if decoder_type == "solver":
            l2_reg = decoder_params.get("l2_reg", None)
            if l2_reg is not None:
                model = ClosedFormSolverHDRegressor(l2_reg=float(l2_reg))
                model.fit(X_tr_scaled, y_tr_scaled)
            else:
                model = ClosedFormSolverHDRegressor()
                model.tune_lambda(X_tr_scaled, y_tr_scaled, X_val_scaled, y_val_scaled)
        elif decoder_type == "iterative":
            n_models = int(decoder_params.get("num_models", 4))
            lr = float(decoder_params.get("learning_rate", 0.05))
            c_lr = float(decoder_params.get("cluster_lr", lr * 10))
            n_epochs = int(decoder_params.get("epochs", 100))
            
            model = IterativeFeedbackHDRegressor(
                num_models=n_models,
                learning_rate=lr,
                cluster_lr=c_lr,
                epochs=n_epochs
            )
            model.fit(X_tr_scaled, y_tr_scaled)
        else:
            raise ValueError(f"Unsupported decoder paradigm: {decoder_type}")
            
        train_time = time.time() - start_train
        
        # 5. Measure Pure Inference Latency on Test Partition
        start_infer = time.time()
        y_pred_scaled = model.predict(X_te_scaled)
        infer_time = time.time() - start_infer
        
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_te_true = prepared['y_te_original']
        
        # Record predictions across seeds
        all_runs_raw_preds.append(y_pred)
        all_runs_std_preds.append(y_pred_scaled)
        y_te_true_saved = y_te_true
        y_te_scaled_true_saved = y_te_scaled_true
        
        # 6. Metrics Recording per Seed Run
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
    
    # Compute true independent residuals by averaging predictions across seeds
    mean_raw_pred = np.mean(all_runs_raw_preds, axis=0)
    mean_std_pred = np.mean(all_runs_std_preds, axis=0)
    independent_raw_errors = np.abs(y_te_true_saved - mean_raw_pred)
    independent_std_errors = np.abs(y_te_scaled_true_saved - mean_std_pred)
    
    return summary, independent_raw_errors, independent_std_errors, last_run_data


# =====================================================================
# 5. Academic Plotting Module (6 Publication-Grade Figures)
# =====================================================================
def plot_phase2_evaluations(
    all_results: Dict[str, Any],
    pooled_wilcoxon: Optional[Dict[str, Any]],
    last_runs_master: Dict[str, Any],
    decoder_name: str,
    fig_dir: str
):
    setup_publication_style()
    
    datasets = [d for d in all_results.keys() if isinstance(all_results[d], dict) and "encoders" in all_results[d]]
    encoders = ["SMILES_1D", "Advanced_HDF"]
    encoder_labels = {
        "SMILES_1D": "1D SMILES\n(Baseline)",
        "Advanced_HDF": "Advanced HDF\n(Graph+FPE)"
    }
    
    plot_rows = []
    for d in datasets:
        for enc in encoders:
            if enc in all_results[d]["encoders"]:
                enc_data = all_results[d]["encoders"][enc]
                
                # Defensive key extraction to prevent KeyError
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
    # Figure 1: Performance Comparison Bar Chart (R2 and RMSE)
    # -------------------------------------------------------------
    plot_dual_bar_comparison(
        df_plot,
        "Dataset",
        "Encoder",
        y_cols=["R2_mean", "RMSE_mean"],
        titles=[
            f"(a) Predictive Accuracy (R2 Score | {decoder_name.upper()})",
            f"(b) Residual Error (RMSE | {decoder_name.upper()})",
        ],
        ylabels=["Mean R2 Score (Higher is Better)", "Mean RMSE (Lower is Better)"],
        figsize=(14, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".3f",
        ylims=[(0.0, max(0.85, df_plot["R2_mean"].max() * 1.15)), None],
        suptitle=f"Phase 2: Representation Leap (1D SMILES vs Advanced HDF using {decoder_name.upper()})",
        output_path=os.path.join(fig_dir, "fig1_encoder_performance_comparison"),
    )

    # -------------------------------------------------------------
    # Figure 2: Molecular Feature Encoding Latency Comparison (Seconds)
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_plot,
        "Dataset",
        "Encoding_Time",
        "Encoder",
        title="Molecular Representation Encoding Latency Comparison (Pure CPU)",
        ylabel="Encoding Time (seconds)",
        xlabel="Benchmark Dataset",
        figsize=(10, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".2f",
        output_path=os.path.join(fig_dir, "fig2_encoder_encoding_time"),
    )

    # -------------------------------------------------------------
    # Figure 3: Pure Model Training Overhead (Seconds)
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_plot,
        "Dataset",
        "Train_Time",
        "Encoder",
        title=f"Pure Model Training Overhead per Run ({decoder_name.upper()} | Pure CPU)",
        ylabel="Mean Training Time (seconds)",
        xlabel="Benchmark Dataset",
        figsize=(10, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".3f",
        output_path=os.path.join(fig_dir, "fig3_encoder_training_time"),
    )

    # -------------------------------------------------------------
    # Figure 4: Pure Inference Latency on Test Partition (Milliseconds)
    # -------------------------------------------------------------
    plot_bar_comparison(
        df_plot,
        "Dataset",
        "Infer_Time_ms",
        "Encoder",
        title=f"Pure Inference Latency per Test Partition ({decoder_name.upper()} | Pure CPU)",
        ylabel="Mean Inference Latency (milliseconds)",
        xlabel="Benchmark Dataset",
        figsize=(10, 5),
        edgecolor="k",
        add_labels=True,
        label_format=".2f",
        output_path=os.path.join(fig_dir, "fig4_encoder_inference_latency"),
    )

    # -------------------------------------------------------------
    # Figure 5: Pooled Standardized Residual Distributions & Wilcoxon Test
    # -------------------------------------------------------------
    if pooled_wilcoxon:
        plot_wilcoxon_residual_distribution(
            pooled_wilcoxon["smiles_errors"],
            pooled_wilcoxon["hdf_errors"],
            labels=["1D SMILES\n(Baseline)", "Advanced HDF\n(Graph+FPE)"],
            title="RO3: Global Hypothesis Testing on Encoder Residual Distributions",
            ylabel="Standardized Absolute Residuals (|z_true - z_pred|)",
            test_result=pooled_wilcoxon["test_result"],
            test_description=f"Pooled Wilcoxon Signed-Rank Test (HDF vs SMILES | {decoder_name.upper()}):",
            output_path=os.path.join(fig_dir, "fig5_wilcoxon_encoder_residual_distributions"),
        )

    # -------------------------------------------------------------
    # Figure 6: Parity Plots (Ground Truth vs Predicted Property)
    # -------------------------------------------------------------
    target_d = datasets[0] if datasets else None
    if target_d and target_d in last_runs_master:
        d_runs = last_runs_master[target_d]
        active_encs = [enc for enc in encoders if enc in d_runs]
        
        if active_encs:
            panel_colors = {
                "Advanced_HDF": "#2ECC71",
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
                suptitle=f"Parity Plots: Generalization Fit on {target_d.upper()} Test Partition ({decoder_name.upper()})",
                output_path=os.path.join(fig_dir, "fig6_parity_scatter_plots"),
                figsize_per_panel=(6, 5),
                point_size=40,
            )


# =====================================================================
# 6. Main Execution Flow
# =====================================================================
def main():
    args = parse_args()
    
    # Resolve Phase 2 configuration from YAML file
    config, loaded_path = find_config_file(args.config, phase="phase2",
                                           script_dir=os.path.dirname(os.path.abspath(__file__)))
    if loaded_path:
        print(f"Loaded optimal Phase 2 configuration from: {loaded_path}")
    else:
        print("No configuration file found in configs/. Using default fallback parameters.")

    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, "phase2", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("PHASE 2: MOLECULAR REPRESENTATION BENCHMARKING (SMILES VS ADVANCED HDF)")
    print(f"   Target Datasets : {[d.upper() for d in args.datasets]}")
    print(f"   Split Method    : SCAFFOLD SPLIT (80% Train / 10% Valid / 10% Test)")
    print(f"   Selected Decoder: {args.decoder.upper()} (Controlled across both encoders)")
    print(f"   Iterations      : {args.iterations} Seeded Runs per Dataset")
    print(f"   Output Directory: {output_dir}")
    print("=" * 70)

    all_results = {}
    last_runs_master = {}
    pooled_std_errors = {"SMILES_1D": [], "Advanced_HDF": []}
    
    for dataset in args.datasets:
        d_key = dataset.lower().strip()
        print(f"\n=======================================================")
        print(f"BENCHMARKING REPRESENTATION ON: {d_key.upper()}")
        print(f"=======================================================")
        
        smiles_list, targets = load_and_clean_dataset(d_key, data_dir=args.data_dir)
        print(f"Dataset loaded. Total valid molecules: {len(smiles_list)}")
        
        d_cfg = config.get(d_key, {}) if config else {}
        hdf_cfg = d_cfg.get("best_advanced_hdf", {})
        smi_cfg = d_cfg.get("best_smiles_1d", {})
        
        dataset_results = {"encoders": {}, "wilcoxon_test": None}
        dataset_raw_errors = {}
        last_runs_master[d_key] = {}
        
        # -------------------------------------------------------------
        # 1. Evaluate Control Baseline: 1D SMILES Encoder
        # -------------------------------------------------------------
        smi_dim = args.dim if args.dim is not None else int(smi_cfg.get("dim", 1000))
        smi_gram = args.gramsize if args.gramsize is not None else int(smi_cfg.get("gramsize", 3))
        
        # Resolve decoder hyperparameters for SMILES baseline
        smi_dec_type = args.decoder
        if smi_dec_type == "solver":
            smi_l2 = smi_cfg.get("l2_reg", 1.0)
            smi_dec_params = {"l2_reg": smi_l2}
        else:
            smi_dec_params = {
                "num_models": smi_cfg.get("num_models", 4),
                "learning_rate": smi_cfg.get("learning_rate", 0.05),
                "epochs": smi_cfg.get("epochs", 100)
            }
            
        print(f"\nEncoding with 1D SMILES Encoder (Dim: {smi_dim}, Gramsize: {smi_gram})...")
        t0_smi = time.time()
        smi_encoder = MoleHDSMILESEncoder(dim=smi_dim, gramsize=smi_gram, random_state=42)
        data_HV_smi = smi_encoder.encode(smiles_list)
        t_enc_smi = time.time() - t0_smi
        print(f"SMILES Encoding complete in {t_enc_smi:.2f}s. Matrix shape: {data_HV_smi.shape}")
        
        summary_smi, raw_err_smi, std_err_smi, last_run_smi = evaluate_encoder_pipeline(
            encoder_name="SMILES_1D",
            data_HV=data_HV_smi,
            smiles_list=smiles_list,
            targets=targets,
            decoder_type=smi_dec_type,
            decoder_params=smi_dec_params,
            iterations=args.iterations
        )
        summary_smi["encoding_time_sec"] = float(t_enc_smi)
        dataset_results["encoders"]["SMILES_1D"] = summary_smi
        dataset_raw_errors["SMILES_1D"] = raw_err_smi
        pooled_std_errors["SMILES_1D"].extend(std_err_smi)
        last_runs_master[d_key]["SMILES_1D"] = last_run_smi
        
        print("\n" + format_metrics_summary(summary_smi, model_name=f"1D SMILES ({smi_dec_type.upper()})", dataset_name=d_key.upper()) + "\n")

        # -------------------------------------------------------------
        # 2. Evaluate Experimental Group: Advanced HDF Graph Encoder
        # -------------------------------------------------------------
        hdf_dim = args.dim if args.dim is not None else int(hdf_cfg.get("dim", 1000))
        hdf_depth = args.depth if args.depth is not None else int(hdf_cfg.get("depth", 3))
        hdf_sigma = args.sigma if args.sigma is not None else float(hdf_cfg.get("sigma", 1.0))
        
        if args.use_bond_types is not None:
            hdf_bonds = args.use_bond_types
        else:
            hdf_bonds = bool(hdf_cfg.get("use_bond_types", True))
            
        if args.use_chirality is not None:
            hdf_chiral = args.use_chirality
        else:
            hdf_chiral = bool(hdf_cfg.get("use_chirality", True))
            
        hdf_dec_type = args.decoder
        if hdf_dec_type == "solver":
            hdf_dec_params = {"l2_reg": hdf_cfg.get("l2_reg", None)}
        else:
            hdf_dec_params = {
                "num_models": hdf_cfg.get("num_models", 4),
                "learning_rate": hdf_cfg.get("learning_rate", 0.05),
                "epochs": hdf_cfg.get("epochs", 100)
            }
            
        print(f"\nEncoding with Advanced HDF Graph Encoder (Dim: {hdf_dim}, Depth: {hdf_depth}, Sigma: {hdf_sigma}, Bonds: {hdf_bonds}, Chirality: {hdf_chiral})...")
        t0_hdf = time.time()
        hdf_encoder = AdvancedGraphEncoder(
            dim=hdf_dim,
            depth=hdf_depth,
            sigma=hdf_sigma,
            seed=42,
            use_global_attributes=(hdf_sigma > 0.0),
            use_bond_types=hdf_bonds,
            use_chirality=hdf_chiral
        )
        data_HV_hdf = hdf_encoder.encode(smiles_list)
        t_enc_hdf = time.time() - t0_hdf
        print(f"HDF Graph Encoding complete in {t_enc_hdf:.2f}s. Matrix shape: {data_HV_hdf.shape}")
        
        summary_hdf, raw_err_hdf, std_err_hdf, last_run_hdf = evaluate_encoder_pipeline(
            encoder_name="Advanced_HDF",
            data_HV=data_HV_hdf,
            smiles_list=smiles_list,
            targets=targets,
            decoder_type=hdf_dec_type,
            decoder_params=hdf_dec_params,
            iterations=args.iterations
        )
        summary_hdf["encoding_time_sec"] = float(t_enc_hdf)
        dataset_results["encoders"]["Advanced_HDF"] = summary_hdf
        dataset_raw_errors["Advanced_HDF"] = raw_err_hdf
        pooled_std_errors["Advanced_HDF"].extend(std_err_hdf)
        last_runs_master[d_key]["Advanced_HDF"] = last_run_hdf
        
        print("\n" + format_metrics_summary(summary_hdf, model_name=f"ADVANCED HDF ({hdf_dec_type.upper()})", dataset_name=d_key.upper()) + "\n")

        # -------------------------------------------------------------
        # 3. Individual Dataset Wilcoxon Signed-Rank Test (HDF vs. SMILES)
        # -------------------------------------------------------------
        if "Advanced_HDF" in dataset_raw_errors and "SMILES_1D" in dataset_raw_errors:
            print(f"--- Statistical Hypothesis Testing for {d_key.upper()} (HDF vs. SMILES | {args.decoder.upper()}) ---")
            d_wilcoxon = compute_wilcoxon_signed_rank(
                dataset_raw_errors["Advanced_HDF"],
                dataset_raw_errors["SMILES_1D"],
                alternative="two-sided"
            )
            print(f"   Wilcoxon W Statistic : {d_wilcoxon['statistic']:.4f}")
            print(f"   Asymptotic p-value   : {d_wilcoxon['p_value']:.4e}")
            print(f"   Significant (p < 0.05): {d_wilcoxon['significant_at_0_05']}\n")
            dataset_results["wilcoxon_test"] = d_wilcoxon
            
        all_results[d_key] = dataset_results

    # -------------------------------------------------------------
    # 4. Global Pooled Wilcoxon Signed-Rank Test (Standardized Residuals)
    # -------------------------------------------------------------
    pooled_test_pkg = None
    if len(pooled_std_errors["Advanced_HDF"]) > 0 and len(pooled_std_errors["SMILES_1D"]) > 0:
        print("=" * 70)
        print(f"GLOBAL STATISTICAL HYPOTHESIS TESTING (POOLED RESIDUALS | {args.decoder.upper()})")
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
    # 5. Generate and Save Publication-Quality Figures
    # -------------------------------------------------------------
    print(f"Generating consolidated Phase 2 evaluation figures into: {output_dir}...")
    plot_phase2_evaluations(all_results, pooled_test_pkg, last_runs_master, args.decoder, output_dir)
    print("All 6 Figures generated successfully:")
    print("  1. fig1_encoder_performance_comparison.png (R2 & RMSE)")
    print("  2. fig2_encoder_encoding_time.png (Molecular Feature Encoding Latency in Seconds)")
    print("  3. fig3_encoder_training_time.png (Pure Model Training Overhead in Seconds)")
    print("  4. fig4_encoder_inference_latency.png (Pure Inference Latency in Milliseconds)")
    print("  5. fig5_wilcoxon_encoder_residual_distributions.png (Statistical Test)")
    print("  6. fig6_parity_scatter_plots.png (Ground Truth vs Prediction)")

    # -------------------------------------------------------------
    # 6. Save Structured Metrics JSON
    # -------------------------------------------------------------
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4, cls=NpEncoder)
    print(f"Phase 2 benchmark metrics JSON saved to: {json_path}\n")


if __name__ == "__main__":
    main()