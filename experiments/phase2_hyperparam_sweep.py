import os
import yaml
import itertools
import argparse
import importlib
from datetime import datetime
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from utils import (
    ensure_project_imports,
    setup_publication_style,
    load_phase_config,
    plot_dual_bar_comparison,
    plot_box_comparison,
    plot_line_comparison,
    plot_bar_comparison
)

# Ensure imports from the project root directory
ensure_project_imports()

from src.utils.dataset import load_and_clean_dataset, scaffold_split
from src.encoders.smiles_encoder import MoleHDSMILESEncoder
from src.encoders.advanced_encoder import AdvancedGraphEncoder
from src.models.iterative_based import IterativeFeedbackHDRegressor
from src.models.solver_based import ClosedFormSolverHDRegressor


# =====================================================================
# 1. Global Plotting Style (IEEE / ACM Publication Ready)
# =====================================================================
setup_publication_style()


# =====================================================================
# 2. Argument Parser & Config Utilities
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2: Molecular Encoder Sweep Driven by a Fixed Decoder Paradigm."
    )
    parser.add_argument(
        "--decoder", type=str, default="iterative", choices=["solver", "iterative"],
        help="Decoder paradigm to drive the Phase 2 encoder sweep: 'solver' (default, FLASH) or 'iterative' (RegHD)."
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML configuration file. Defaults to configs/grid_search.yaml."
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Directory containing molecular datasets. Defaults to ../data."
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Root output directory. Defaults to outputs/phase2."
    )
    return parser.parse_args()


def generate_grid(param_dict: Dict[str, List[Any]]):
    keys = list(param_dict.keys())
    values = list(param_dict.values())
    for combination in itertools.product(*values):
        yield dict(zip(keys, combination))


# =====================================================================
# 3. Phase 2 Hyperparameter Sweep Execution Engine
# =====================================================================
def run_experiment_phase2(config: Dict[str, Any], data_dir: str, target_decoder: str = "solver") -> pd.DataFrame:
    results = []
    datasets = config['experiment'].get('datasets', ["esol", "freesolv", "lipophilicity"])
    val_seed = config['experiment'].get('validation_seed', 42)
    
    dims = config['global_hyperparams']['dim']
    encoders_cfg = config['encoders']
    decoders_cfg = config['decoders']
    
    # Pre-configure solver candidates
    solver_cfg = decoders_cfg['solver_based']['l2_reg']
    l2_candidates = np.logspace(solver_cfg['min_exp'], solver_cfg['max_exp'], solver_cfg['num_steps']).tolist()
    iter_candidates = list(generate_grid(decoders_cfg.get('iterative_based', {})))

    struct_param_space = {
        'depth': encoders_cfg['advanced_hdf']['message_passing_depth'],
        'use_bond_types': encoders_cfg['advanced_hdf']['use_bond_types'],
        'use_chirality': encoders_cfg['advanced_hdf']['use_chirality']
    }
    struct_combinations = list(generate_grid(struct_param_space))
    sigma_candidates = encoders_cfg['advanced_hdf']['fpe_step_scale']
    has_positive_sigma = any(float(s) > 0.0 for s in sigma_candidates)
    smiles_grams = encoders_cfg.get('smiles_1d', {}).get('gramsize', [3])

    try:
        advanced_core = importlib.import_module("advanced_core")
        prepare_batch_rs = advanced_core.prepare_batch_rs
        encode_batch_rs = advanced_core.encode_batch_rs
    except Exception as exc:
        raise RuntimeError(
            "Rust extension 'advanced_core' is required for Phase 2 sweep. "
            "Run 'maturin develop --release' first."
        ) from exc

    print(f"Executing Phase 2 Sweep using target decoder: {target_decoder.upper()}")

    for dataset in datasets:
        d_name = dataset.lower().strip()
        print(f"\n=======================================================")
        print(f"STARTING PHASE 2 SWEEP: {d_name.upper()}")
        print(f"=======================================================")
        
        smiles_list, targets = load_and_clean_dataset(d_name, data_dir=data_dir)
        n_mols = len(smiles_list)
        print(f"Loaded {n_mols} valid molecules.")

        # -------------------------------------------------------------
        # ACCELERATION 1: Pre-calculate exact Scaffold Split indices once.
        # Uses integer IDs directly to avoid O(N^2) target-value matching.
        # -------------------------------------------------------------
        sample_ids = np.arange(n_mols)
        id_tr, id_val, id_te, _, _, _ = scaffold_split(
            smiles_list, targets, data_HV=sample_ids[:, np.newaxis],
            frac_train=0.8, frac_valid=0.1, frac_test=0.1,
            random_state=val_seed
        )
        train_idx = id_tr.flatten().astype(np.int64)
        val_idx = id_val.flatten().astype(np.int64)
        test_idx = id_te.flatten().astype(np.int64)

        # -------------------------------------------------------------
        # ACCELERATION 2: Pre-standardize Targets once per dataset!
        # -------------------------------------------------------------
        y_tr = targets[train_idx]
        y_val = targets[val_idx]
        y_te = targets[test_idx]

        y_scaler = StandardScaler()
        y_tr_s = y_scaler.fit_transform(y_tr.reshape(-1, 1)).flatten()
        y_val_s = y_scaler.transform(y_val.reshape(-1, 1)).flatten()
        y_te_true = np.asarray(y_te, dtype=np.float64).flatten()

        def fit_and_record(X_tr_s, X_val_s, X_te_s, base_record):
            if target_decoder == "solver":
                solver_model = ClosedFormSolverHDRegressor()
                solver_model.tune_lambda(X_tr_s, y_tr_s, X_val_s, y_val_s, lambda_candidates=l2_candidates)

                y_pred_val = y_scaler.inverse_transform(solver_model.predict(X_val_s).reshape(-1, 1)).flatten()
                y_pred_te = y_scaler.inverse_transform(solver_model.predict(X_te_s).reshape(-1, 1)).flatten()

                rec = dict(base_record)
                rec.update({
                    'Model': 'Closed-Form Solver',
                    'L2_Reg': float(solver_model.l2_reg),
                    'Num_Models': 1,
                    'Learning_Rate': 0.0,
                    'Epochs': 0,
                    'Val_R2': float(r2_score(y_val, y_pred_val)),
                    'Val_RMSE': float(np.sqrt(mean_squared_error(y_val, y_pred_val))),
                    'Val_MAE': float(mean_absolute_error(y_val, y_pred_val)),
                    'Test_R2': float(r2_score(y_te_true, y_pred_te)),
                    'Test_RMSE': float(np.sqrt(mean_squared_error(y_te_true, y_pred_te))),
                    'Test_MAE': float(mean_absolute_error(y_te_true, y_pred_te))
                })
                results.append(rec)

            elif target_decoder == "iterative":
                for i_cfg in iter_candidates:
                    lr = float(i_cfg['learning_rate'])
                    n_models = int(i_cfg['num_models'])
                    epochs = int(i_cfg['epochs'])
                    iter_model = IterativeFeedbackHDRegressor(
                        num_models=n_models,
                        learning_rate=lr,
                        cluster_lr=lr * 10.0,
                        epochs=epochs,
                    )
                    iter_model.fit(X_tr_s, y_tr_s)

                    y_pred_val = y_scaler.inverse_transform(iter_model.predict(X_val_s).reshape(-1, 1)).flatten()
                    y_pred_te = y_scaler.inverse_transform(iter_model.predict(X_te_s).reshape(-1, 1)).flatten()

                    rec = dict(base_record)
                    rec.update({
                        'Model': 'Iterative Feedback',
                        'L2_Reg': 0.0,
                        'Num_Models': n_models,
                        'Learning_Rate': lr,
                        'Epochs': epochs,
                        'Val_R2': float(r2_score(y_val, y_pred_val)),
                        'Val_RMSE': float(np.sqrt(mean_squared_error(y_val, y_pred_val))),
                        'Val_MAE': float(mean_absolute_error(y_val, y_pred_val)),
                        'Test_R2': float(r2_score(y_te_true, y_pred_te)),
                        'Test_RMSE': float(np.sqrt(mean_squared_error(y_te_true, y_pred_te))),
                        'Test_MAE': float(mean_absolute_error(y_te_true, y_pred_te))
                    })
                    results.append(rec)

        for dim in dims:
            print(f"\n>>> Hypervector Dimension: D = {dim}")

            # Track A: Control Baseline (1D SMILES Encoder)
            for gram in smiles_grams:
                smiles_enc = MoleHDSMILESEncoder(dim=dim, gramsize=gram, random_state=val_seed)
                data_HV_smiles = smiles_enc.encode(smiles_list)
                
                # Fast numpy slice (0.0001 seconds!)
                X_tr = data_HV_smiles[train_idx]
                X_val = data_HV_smiles[val_idx]
                X_te = data_HV_smiles[test_idx]
                
                # Keep feature preprocessing consistent with run_experiments.py
                X_tr_s = normalize(X_tr, norm='l2', axis=1)
                X_val_s = normalize(X_val, norm='l2', axis=1)
                X_te_s = normalize(X_te, norm='l2', axis=1)
                fit_and_record(
                    X_tr_s,
                    X_val_s,
                    X_te_s,
                    {
                        'Dataset': d_name.upper(),
                        'Encoder': 'SMILES_1D',
                        'Dim': dim,
                        'Depth': 0,
                        'FPE_Sigma': 0.0,
                        'Use_Bond': False,
                        'Use_Chirality': False,
                        'Gramsize': gram,
                    }
                )

            # Track B: Advanced HDF Graph Encoder (sigma decoupled)
            hdf_total = len(struct_combinations) * len(sigma_candidates)
            processed = 0

            compute_diameter = has_positive_sigma
            prep_cache = {}
            for use_bonds in encoders_cfg['advanced_hdf']['use_bond_types']:
                for use_chiral in encoders_cfg['advanced_hdf']['use_chirality']:
                    prep_encoder = AdvancedGraphEncoder(
                        dim=dim,
                        depth=1,
                        sigma=1.0,
                        seed=val_seed,
                        use_global_attributes=has_positive_sigma,
                        use_bond_types=bool(use_bonds),
                        use_chirality=bool(use_chiral),
                    )

                    (
                        feat_indices,
                        edge_index,
                        batch_indices,
                        num_graphs,
                        edge_weights,
                        chiral_tags,
                        global_attrs,
                    ) = prepare_batch_rs(
                        smiles_list,
                        prep_encoder.atom_to_idx,
                        prep_encoder.FEATURES,
                        prep_encoder.feature_bins,
                        use_bond_types=bool(use_bonds),
                        bond_residual_weight=prep_encoder.bond_residual_weight,
                        use_chirality=bool(use_chiral),
                        compute_diameter=compute_diameter,
                    )

                    global_attrs_arr = np.asarray(global_attrs, dtype=np.float64) if compute_diameter else None
                    prep_cache[(bool(use_bonds), bool(use_chiral))] = (
                        feat_indices,
                        edge_index,
                        batch_indices,
                        num_graphs,
                        edge_weights,
                        chiral_tags,
                        global_attrs_arr,
                    )

            for s_comb in struct_combinations:
                depth = int(s_comb['depth'])
                use_bonds = bool(s_comb['use_bond_types'])
                use_chiral = bool(s_comb['use_chirality'])

                hdf_enc = AdvancedGraphEncoder(
                    dim=dim,
                    depth=depth,
                    sigma=1.0,
                    seed=val_seed,
                    use_global_attributes=has_positive_sigma,
                    use_bond_types=use_bonds,
                    use_chirality=use_chiral,
                )

                (
                    feat_indices,
                    edge_index,
                    batch_indices,
                    num_graphs,
                    edge_weights,
                    chiral_tags,
                    global_attrs_arr,
                ) = prep_cache[(use_bonds, use_chiral)]

                raw_graph_emb, _ = encode_batch_rs(
                    hdf_enc.codebook,
                    feat_indices,
                    edge_index,
                    batch_indices,
                    num_graphs,
                    depth,
                    hdf_enc.normalize,
                    edge_weights,
                    chiral_tags,
                    hdf_enc.chirality_residual_weight,
                )
                raw_graph_emb = np.asarray(raw_graph_emb, dtype=np.float64)

                for sigma in sigma_candidates:
                    sigma = float(sigma)
                    if sigma > 0.0 and global_attrs_arr is not None:
                        hdf_enc.sigma = sigma
                        h_size = hdf_enc._fractional_power_encoding(global_attrs_arr[:, 0:1], hdf_enc.fpe_phases[0])
                        h_diam = hdf_enc._fractional_power_encoding(global_attrs_arr[:, 1:2], hdf_enc.fpe_phases[1])
                        g_attr = h_size + h_diam
                        data_HV_hdf = raw_graph_emb + hdf_enc.global_attr_weight * normalize(g_attr, norm='l2', axis=1)
                    else:
                        data_HV_hdf = raw_graph_emb

                    X_tr = data_HV_hdf[train_idx]
                    X_val = data_HV_hdf[val_idx]
                    X_te = data_HV_hdf[test_idx]

                    X_tr_s = normalize(X_tr, norm='l2', axis=1)
                    X_val_s = normalize(X_val, norm='l2', axis=1)
                    X_te_s = normalize(X_te, norm='l2', axis=1)

                    fit_and_record(
                        X_tr_s,
                        X_val_s,
                        X_te_s,
                        {
                            'Dataset': d_name.upper(),
                            'Encoder': 'Advanced_HDF',
                            'Dim': dim,
                            'Depth': depth,
                            'FPE_Sigma': sigma,
                            'Use_Bond': use_bonds,
                            'Use_Chirality': use_chiral,
                            'Gramsize': 0,
                        }
                    )

                    processed += 1
                    if processed % 15 == 0 or processed == hdf_total:
                        print(f"  Processed HDF config [{processed:02d}/{hdf_total}] for D={dim}")

    return pd.DataFrame(results)

# =====================================================================
# 4. Academic Plotting Module (Phase 2 Specific Visualizations)
# =====================================================================
def plot_fig1_encoder_leap(df: pd.DataFrame, fig_dir: str):
    """Figure 1: Peak performance comparison between 1D SMILES and Advanced HDF."""
    best_idx = df.groupby(['Dataset', 'Encoder'])['Val_R2'].idxmax()
    best_df = df.loc[best_idx].copy()
    
    fig, axes = plot_dual_bar_comparison(
        best_df, 'Dataset', 'Encoder',
        y_cols=['Test_R2', 'Test_RMSE'],
        titles=['(a) Generalization Accuracy (Test R2 Score)', '(b) Generalization Error (Test RMSE)'],
        ylabels=['Test R2 Score', 'Test RMSE (Lower is Better)'],
        palette='Set2',
        figsize=(14, 5),
        edgecolor='k',
        add_labels=True,
        label_format=".3f",
        suptitle='Figure 1: Representation Breakthrough: 1D SMILES vs. Advanced HDF Graph Encoder',
        output_path=os.path.join(fig_dir, 'fig1_encoder_breakthrough')
    )


def plot_fig2_message_passing_depth(df: pd.DataFrame, fig_dir: str):
    """Figure 2: Impact of Message Passing Depth (L) using peak performance per config."""
    df_hdf = df[df['Encoder'] == 'Advanced_HDF'].copy()
    
    # Extract the peak representation capacity per feature combination
    best_per_config = df_hdf.groupby(
        ['Dataset', 'Dim', 'Depth', 'FPE_Sigma', 'Use_Bond', 'Use_Chirality']
    )['Val_R2'].max().reset_index()
    best_per_config['Depth'] = best_per_config['Depth'].astype(str)
    
    fig, ax = plot_box_comparison(
        best_per_config, 'Depth', 'Val_R2', 'Dataset',
        title='Figure 2: Impact of Message Passing Depth (L Hops) on Peak Representation',
        ylabel='Peak Validation R2 Score',
        xlabel='Neighborhood Propagation Radius (L hops)',
        palette='pastel',
        figsize=(9, 5)
    )
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, 'fig2_message_passing_depth.png'), dpi=300, bbox_inches='tight')


def plot_fig3_fpe_bandwidth(df: pd.DataFrame, fig_dir: str):
    """Figure 3: Impact of FPE Bandwidth Scale (sigma) on continuous attributes."""
    df_hdf = df[df['Encoder'] == 'Advanced_HDF'].copy()
    
    best_per_sigma = df_hdf.groupby(
        ['Dataset', 'FPE_Sigma', 'Depth', 'Dim']
    )['Val_R2'].max().reset_index()
    
    fig, ax = plot_line_comparison(
        best_per_sigma, 'FPE_Sigma', 'Val_R2', 'Dataset',
        title='Figure 3: Impact of Fractional Power Encoding Bandwidth (sigma)',
        ylabel='Peak Validation R2 Score',
        xlabel='Continuous Step Scale / Bandwidth (sigma)',
        palette='deep',
        figsize=(9, 5)
    )
    ax.set_xticks([0.0, 1.0, 2.0, 5.0, 10.0])
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, 'fig3_fpe_bandwidth_scaling.png'), dpi=300, bbox_inches='tight')


def plot_fig4_feature_ablations(df: pd.DataFrame, fig_dir: str):
    """Figure 4: Ablation study on stereochemical chirality and bond-type embeddings."""
    df_hdf = df[df['Encoder'] == 'Advanced_HDF'].copy()
    
    best_ablation = df_hdf.groupby(
        ['Dataset', 'Dim', 'Depth', 'FPE_Sigma', 'Use_Bond', 'Use_Chirality']
    )['Val_R2'].max().reset_index()
    
    best_ablation['Features'] = (
        "Bonds: " + best_ablation['Use_Bond'].astype(str) + 
        "\nChiral: " + best_ablation['Use_Chirality'].astype(str)
    )
    
    fig, ax = plot_bar_comparison(
        best_ablation, 'Features', 'Val_R2', 'Dataset',
        title='Figure 4: Ablation Analysis of Edge Types and Stereochemical Chirality',
        ylabel='Peak Validation R2 Score',
        xlabel='Chemical Embedding Configuration',
        palette='deep',
        figsize=(10, 5.5),
        edgecolor='k',
        add_labels=True,
        label_format=".3f"
    )
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, 'fig4_feature_ablations.png'), dpi=300, bbox_inches='tight')


def plot_fig5_dim_scaling_phase2(df: pd.DataFrame, fig_dir: str):
    """Figure 5: Dimensionality scaling comparison for Advanced HDF and 1D SMILES."""
    best_dim = df.groupby(['Dataset', 'Encoder', 'Dim'])['Val_R2'].max().reset_index()
    best_dim['Series'] = best_dim['Dataset'].astype(str) + ' | ' + best_dim['Encoder'].astype(str)

    fig, ax = plot_line_comparison(
        best_dim,
        'Dim',
        'Val_R2',
        'Series',
        title='Figure 5: Dimensionality Scaling (Advanced HDF vs 1D SMILES)',
        ylabel='Maximum Validation R2 Score',
        xlabel='Hypervector Dimensionality (D)',
        palette='deep',
        figsize=(10.5, 6.0),
        linewidth=2.3,
        markersize=7,
    )

    all_dims = sorted(df['Dim'].unique().tolist())
    ax.set_xticks(all_dims)
    ax.legend(title='Dataset / Encoder', bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.0)
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, 'fig5_dim_scaling_phase2.png'), dpi=300, bbox_inches='tight')


# =====================================================================
# 5. Optimal Parameter Extraction and Export Utility
# =====================================================================
def save_best_phase2_parameters(results_df: pd.DataFrame, output_yaml_path: str) -> Dict[str, Any]:
    best_configs = {}
    datasets = results_df['Dataset'].unique()
    
    for d in datasets:
        d_key = str(d).lower().strip()
        best_configs[d_key] = {}
        
        # 1. Best Configuration for Advanced HDF
        df_d_hdf = results_df[(results_df['Dataset'] == d) & (results_df['Encoder'] == 'Advanced_HDF')]
        if not df_d_hdf.empty:
            best_idx_hdf = df_d_hdf['Val_R2'].idxmax()
            best_row_hdf = df_d_hdf.loc[best_idx_hdf]
            
            hdf_entry = {
                'dim': int(best_row_hdf['Dim']),
                'depth': int(best_row_hdf['Depth']),
                'sigma': float(best_row_hdf['FPE_Sigma']),
                'use_bond_types': bool(best_row_hdf['Use_Bond']),
                'use_chirality': bool(best_row_hdf['Use_Chirality']),
                'decoder_model': str(best_row_hdf['Model']),
                'val_r2': float(best_row_hdf['Val_R2']),
                'val_rmse': float(best_row_hdf['Val_RMSE']),
                'test_r2': float(best_row_hdf['Test_R2']),
                'test_rmse': float(best_row_hdf['Test_RMSE'])
            }
            
            if best_row_hdf['Model'] == 'Closed-Form Solver':
                hdf_entry['l2_reg'] = float(best_row_hdf['L2_Reg'])
            elif best_row_hdf['Model'] == 'Iterative Feedback':
                hdf_entry['num_models'] = int(best_row_hdf['Num_Models'])
                hdf_entry['learning_rate'] = float(best_row_hdf['Learning_Rate'])
                hdf_entry['epochs'] = int(best_row_hdf['Epochs'])
                
            best_configs[d_key]['best_advanced_hdf'] = hdf_entry

        # 2. Best Configuration for 1D SMILES Baseline
        df_d_smi = results_df[(results_df['Dataset'] == d) & (results_df['Encoder'] == 'SMILES_1D')]
        if not df_d_smi.empty:
            best_idx_smi = df_d_smi['Val_R2'].idxmax()
            best_row_smi = df_d_smi.loc[best_idx_smi]
            
            smi_entry = {
                'dim': int(best_row_smi['Dim']),
                'gramsize': int(best_row_smi['Gramsize']),
                'decoder_model': str(best_row_smi['Model']),
                'val_r2': float(best_row_smi['Val_R2']),
                'test_r2': float(best_row_smi['Test_R2']),
                'test_rmse': float(best_row_smi['Test_RMSE'])
            }
            best_configs[d_key]['best_smiles_1d'] = smi_entry

    os.makedirs(os.path.dirname(output_yaml_path), exist_ok=True)
    with open(output_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(best_configs, f, default_flow_style=False, sort_keys=False)
        
    print(f"Optimal Phase 2 parameters successfully exported to: {os.path.abspath(output_yaml_path)}")
    return best_configs


# =====================================================================
# 6. Main Execution Flow
# =====================================================================
if __name__ == "__main__":
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Resolve paths
    config_path = args.config if args.config else os.path.join(script_dir, '../configs/grid_search.yaml')
    data_dir_path = args.data_dir if args.data_dir else os.path.join(script_dir, '../data')
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out = args.output_dir if args.output_dir else os.path.join(script_dir, '../outputs')
    output_dir = os.path.join(base_out, 'phase2_sweep', timestamp)
    fig_dir = os.path.join(output_dir, 'figures')
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    
    # Define output files
    csv_timestamped = os.path.join(output_dir, 'results.csv')
    best_yaml_path = os.path.join(script_dir, '../configs/best_phase2_params.yaml')
    best_yaml_backup = os.path.join(output_dir, 'best_phase2_params.yaml')
    
    # Load configuration
    config = load_phase_config(config_path, phase="phase2")
    
    print("=" * 70)
    print("STARTING PHASE 2: MOLECULAR ENCODER ENHANCEMENT SWEEP")
    print(f"   Target Datasets      : {config['experiment'].get('datasets')}")
    print(f"   Tested Dimensions (D): {config['global_hyperparams']['dim']}")
    print(f"   Selected Decoder     : {args.decoder.upper()}")
    print(f"   Output Directory     : {output_dir}")
    print("=" * 70)
    
    # 1. Run sweep with the designated decoder paradigm only
    results_df = run_experiment_phase2(config, data_dir_path, target_decoder=args.decoder)
    
    # 2. Save structured tabular results
    results_df.to_csv(csv_timestamped, index=False)
    print(f"\nFull experimental results successfully written to:")
    print(f"  -> {csv_timestamped}")
    
    # 3. Extract and persist optimal configurations
    print("\nExtracting and saving optimal Phase 2 hyperparameters...")
    save_best_phase2_parameters(results_df, best_yaml_path)
    save_best_phase2_parameters(results_df, best_yaml_backup)
    
    # 4. Generate all evaluation and ablation figures
    print(f"\nGenerating publication-quality analysis figures into: {fig_dir}...")
    plot_fig1_encoder_leap(results_df, fig_dir)
    plot_fig2_message_passing_depth(results_df, fig_dir)
    plot_fig3_fpe_bandwidth(results_df, fig_dir)
    plot_fig4_feature_ablations(results_df, fig_dir)
    plot_fig5_dim_scaling_phase2(results_df, fig_dir)
    
    print("All 5 Figures generated successfully:")
    print("  1. fig1_encoder_breakthrough.png (SMILES vs Advanced HDF)")
    print("  2. fig2_message_passing_depth.png (L-Hop Neighborhood Propagation)")
    print("  3. fig3_fpe_bandwidth_scaling.png (FPE Continuous Attribute Scaling)")
    print("  4. fig4_feature_ablations.png (Bond Types and Chirality Ablation)")
    print("  5. fig5_dim_scaling_phase2.png (Dimensionality Saturation)")
    print("=" * 70 + "\n")