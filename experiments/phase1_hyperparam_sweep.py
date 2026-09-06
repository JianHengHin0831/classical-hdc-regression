import os
import sys
import yaml
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from utils import (
    ensure_project_imports, 
    setup_publication_style, 
    load_config,
    prepare_and_split_data,
    plot_dual_bar_comparison,
    plot_bar_comparison,
    plot_line_comparison,
    plot_box_comparison
)

ensure_project_imports()

from src.utils.dataset import load_and_clean_dataset
from src.encoders.smiles_encoder import MoleHDSMILESEncoder
from src.models.core_algebraic import CoreAlgebraicHDRegressor
from src.models.iterative_based import IterativeFeedbackHDRegressor
from src.models.solver_based import ClosedFormSolverHDRegressor


# =====================================================================
# 1. Global Plotting Style
# =====================================================================
setup_publication_style()


# =====================================================================
# 2. Grid Utilities
# =====================================================================
def generate_grid(param_dict):
    keys = param_dict.keys()
    vals = param_dict.values()
    for instance in itertools.product(*vals):
        yield dict(zip(keys, instance))


def save_best_hyperparameters(results_df, output_yaml_path):
    best_configs = {}
    
    target_metric = 'Val_R2' if 'Val_R2' in results_df.columns else 'R2'
    best_idx = results_df.groupby(['Dataset', 'Model'])[target_metric].idxmax()
    best_rows = results_df.loc[best_idx].copy()
    
    for _, row in best_rows.iterrows():
        dataset_key = str(row['Dataset']).lower().strip()
        model_key = str(row['Model']).lower().replace(" ", "_").replace("-", "_")
        
        if dataset_key not in best_configs:
            best_configs[dataset_key] = {}
            
        model_params = {
            'dim': int(row['Dim']),
            'val_r2': float(row['Val_R2']) if 'Val_R2' in row else float(row['R2']),
            'val_rmse': float(row['RMSE']),
            'test_r2': float(row['Test_R2']) if 'Test_R2' in row else None,
            'test_rmse': float(row['Test_RMSE']) if 'Test_RMSE' in row else None
        }
        
        if 'solver' in model_key:
            model_params['l2_reg'] = float(row['L2_Reg'])
        elif 'iterative' in model_key:
            model_params['num_models'] = int(row['num_models'])
            model_params['learning_rate'] = float(row['learning_rate'])
            model_params['cluster_lr'] = float(row['learning_rate'] * 10)
            model_params['epochs'] = int(row['epochs'])
        elif 'core_algebraic' in model_key:
            model_params['num_levels'] = int(row['Num_Levels'])
            if 'Binarize' in row and pd.notna(row['Binarize']):
                model_params['binarize'] = bool(row['Binarize'])
                
        best_configs[dataset_key][model_key] = model_params

    os.makedirs(os.path.dirname(output_yaml_path), exist_ok=True)
    with open(output_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(best_configs, f, default_flow_style=False, sort_keys=False)
        
    print(f"Optimal hyperparameters successfully extracted and saved to: {os.path.abspath(output_yaml_path)}")
    return best_configs


# =====================================================================
# 3. Phase 1 Hyperparameter Sweep Engine
# =====================================================================
def run_experiment_phase1(config, data_dir):
    results = []
    phase1_cfg = config['phase1']
    datasets = config['experiment']['datasets']
    global_dims = phase1_cfg['global_hyperparams']['dim']
    val_seed = config['experiment'].get('validation_seed', 42)

    core_config = phase1_cfg['decoders']['core_algebraic']
    solver_cfg = phase1_cfg['decoders']['solver_based']['l2_reg']
    iter_grid = list(generate_grid(phase1_cfg['decoders']['iterative_based']))
    
    # Generate 50 log-spaced lambda values from 10^-1 to 10^6
    l2_regs = np.logspace(solver_cfg['min_exp'], solver_cfg['max_exp'], solver_cfg['num_steps']).tolist()

    for dataset in datasets:
        dataset_name = dataset.lower().strip()
        print(f"\n================ Loading & Cleaning {dataset_name.upper()} ================")
        smiles_list, targets = load_and_clean_dataset(dataset_name, data_dir=data_dir)

        for dim in global_dims:
            print(f"\n--- Evaluating Dimension D={dim} on {dataset_name.upper()} ---")
            
            # Encode molecular hypervectors via SMILES 1D encoder
            encoder = MoleHDSMILESEncoder(dim=dim, gramsize=3, random_state=val_seed)
            data_HV = encoder.encode(smiles_list)

            # Unified split + scaling + normalization
            prepared = prepare_and_split_data(
                smiles_list,
                targets,
                data_HV,
                seed=val_seed,
                apply_l2_norm=True,
            )
            X_tr_scaled = prepared['X_tr_scaled']
            X_val_scaled = prepared['X_val_scaled']
            X_te_scaled = prepared['X_te_scaled']
            y_tr_scaled = prepared['y_tr_scaled']
            y_val_scaled = prepared['y_val_scaled']
            y_scaler = prepared['y_scaler']
            y_val_arr = prepared['y_val_original']
            y_te_arr = prepared['y_te_original']

            # ---------------------------------------------------------
            # Paradigm A: Core-Algebraic (Baseline)
            # ---------------------------------------------------------
            for k in core_config['num_levels']:
                model = CoreAlgebraicHDRegressor(num_levels=k, seed=val_seed)
                model.fit(X_tr_scaled, y_tr_scaled)
                
                # Validation evaluation (for hyperparameter selection)
                y_pred_val_s = model.predict(X_val_scaled)
                y_pred_val = y_scaler.inverse_transform(y_pred_val_s.reshape(-1, 1)).flatten()
                val_r2 = r2_score(y_val_arr, y_pred_val)
                val_rmse = np.sqrt(mean_squared_error(y_val_arr, y_pred_val))
                val_mae = mean_absolute_error(y_val_arr, y_pred_val)

                # Independent test evaluation 
                y_pred_te_s = model.predict(X_te_scaled)
                y_pred_te = y_scaler.inverse_transform(y_pred_te_s.reshape(-1, 1)).flatten()
                test_r2 = r2_score(y_te_arr, y_pred_te)
                test_rmse = np.sqrt(mean_squared_error(y_te_arr, y_pred_te))
                test_mae = mean_absolute_error(y_te_arr, y_pred_te)
                
                results.append({
                    'Dataset': dataset_name.upper(), 'Model': 'Core-Algebraic', 'Dim': dim,
                    'Num_Levels': k,
                    'RMSE': float(val_rmse),
                    'MAE': float(val_mae),
                    'R2': float(val_r2),
                    'Val_R2': float(val_r2),
                    'Test_R2': float(test_r2),
                    'Test_RMSE': float(test_rmse),
                    'Test_MAE': float(test_mae)
                })

            # ---------------------------------------------------------
            # Paradigm B: Closed-form Solver (FLASH)
            # ---------------------------------------------------------
            for l2 in l2_regs:
                model = ClosedFormSolverHDRegressor(l2_reg=l2)
                model.fit(X_tr_scaled, y_tr_scaled)
                
                # Validation evaluation
                y_pred_val_s = model.predict(X_val_scaled)
                y_pred_val = y_scaler.inverse_transform(y_pred_val_s.reshape(-1, 1)).flatten()
                val_r2 = r2_score(y_val_arr, y_pred_val)
                val_rmse = np.sqrt(mean_squared_error(y_val_arr, y_pred_val))
                val_mae = mean_absolute_error(y_val_arr, y_pred_val)

                # Independent test evaluation
                y_pred_te_s = model.predict(X_te_scaled)
                y_pred_te = y_scaler.inverse_transform(y_pred_te_s.reshape(-1, 1)).flatten()
                test_r2 = r2_score(y_te_arr, y_pred_te)
                test_rmse = np.sqrt(mean_squared_error(y_te_arr, y_pred_te))
                test_mae = mean_absolute_error(y_te_arr, y_pred_te)
                
                results.append({
                    'Dataset': dataset_name.upper(), 'Model': 'Closed-Form Solver', 'Dim': dim,
                    'L2_Reg': float(l2),
                    'RMSE': float(val_rmse),
                    'MAE': float(val_mae),
                    'R2': float(val_r2),
                    'Val_R2': float(val_r2),
                    'Test_R2': float(test_r2),
                    'Test_RMSE': float(test_rmse),
                    'Test_MAE': float(test_mae)
                })

            # ---------------------------------------------------------
            # Paradigm C: Iterative Feedback (RegHD)
            # ---------------------------------------------------------
            for params in iter_grid:
                c_lr = params['learning_rate'] * 10
                model = IterativeFeedbackHDRegressor(
                    num_models=params['num_models'],
                    learning_rate=params['learning_rate'],
                    cluster_lr=c_lr,
                    epochs=params['epochs']
                )
                model.fit(X_tr_scaled, y_tr_scaled)
                
                # Validation evaluation
                y_pred_val_s = model.predict(X_val_scaled)
                y_pred_val = y_scaler.inverse_transform(y_pred_val_s.reshape(-1, 1)).flatten()
                val_r2 = r2_score(y_val_arr, y_pred_val)
                val_rmse = np.sqrt(mean_squared_error(y_val_arr, y_pred_val))
                val_mae = mean_absolute_error(y_val_arr, y_pred_val)

                # Independent test evaluation
                y_pred_te_s = model.predict(X_te_scaled)
                y_pred_te = y_scaler.inverse_transform(y_pred_te_s.reshape(-1, 1)).flatten()
                test_r2 = r2_score(y_te_arr, y_pred_te)
                test_rmse = np.sqrt(mean_squared_error(y_te_arr, y_pred_te))
                test_mae = mean_absolute_error(y_te_arr, y_pred_te)
                
                results.append({
                    'Dataset': dataset_name.upper(), 'Model': 'Iterative Feedback', 'Dim': dim,
                    **params,
                    'RMSE': float(val_rmse),
                    'MAE': float(val_mae),
                    'R2': float(val_r2),
                    'Val_R2': float(val_r2),
                    'Test_R2': float(test_r2),
                    'Test_RMSE': float(test_rmse),
                    'Test_MAE': float(test_mae)
                })

    return pd.DataFrame(results)


# =====================================================================
# 4. Plotting Functions
# =====================================================================
def plot_fig1_paradigm_comparison(df, out_dir):
    """Figure 1: Maximum validation R2 and minimum RMSE across three paradigms."""
    best_idx = df.groupby(['Dataset', 'Model'])['R2'].idxmax()
    best_df = df.loc[best_idx].copy()
    r2_min = best_df['R2'].min()
    r2_ymin = r2_min * 1.5 if r2_min < 0 else 0.0
    
    fig, axes = plot_dual_bar_comparison(
        best_df, 'Dataset', 'Model',
        y_cols=['R2', 'RMSE'],
        titles=[r'(a) Predictive Accuracy ($R^2 \uparrow$)', r'(b) Residual Error (RMSE $\downarrow$)'],
        ylabels=[r'Max $R^2$ Score', 'Min RMSE'],
        palette='Set2',
        figsize=(14, 5.5),
        edgecolor='k',
        add_labels=True,
        label_format=".2f",
        ylims=[(r2_ymin, 0.8), None],
        suptitle='Figure 1: Performance Comparison of Classical HDC Regression Paradigms',
        output_path=os.path.join(out_dir, 'fig1_paradigm_comparison')
    )


def plot_fig2_core_algebraic_details(df, out_dir):
    """Figure 2: Impact of target discretisation levels (K) on Core-Algebraic model."""
    df_core = df[df['Model'] == 'Core-Algebraic'].copy()
    agg_core = df_core.groupby(['Dataset', 'Num_Levels'])['R2'].mean().reset_index()
    agg_core['Num_Levels'] = agg_core['Num_Levels'].astype(str)

    fig, ax = plot_bar_comparison(
        agg_core, 'Num_Levels', 'R2', 'Dataset',
        title=r'Figure 2: Impact of Target Discretisation Levels ($K$) on Core-Algebraic Paradigm',
        ylabel=r'$R^2$ Score (Negative)',
        xlabel=r'Quantisation Levels ($K$)',
        palette='pastel',
        figsize=(12, 5),
        output_path=os.path.join(out_dir, 'fig2_core_algebraic_isotropy')
    )


def plot_fig3_solver_l2_trend(df, out_dir):
    """Figure 3: Regularisation curve across log-spaced lambda values."""
    df_solver = df[df['Model'] == 'Closed-Form Solver'].copy()
    df_solver['L2_Reg'] = df_solver['L2_Reg'].astype(float)
    
    target_dim = 4000 if 4000 in df_solver['Dim'].values else df_solver['Dim'].unique()[0]
    df_solver_dim = df_solver[df_solver['Dim'] == target_dim]

    fig, ax = plot_line_comparison(
        df_solver_dim,
        'L2_Reg',
        'R2',
        'Dataset',
        title=f'Figure 3: Impact of $L_2$ Regularisation ($\lambda$) on Closed-Form Solver (Dim={target_dim})',
        ylabel=r'$R^2$ Score',
        xlabel=r'$L_2$ Regularisation Coefficient ($\lambda$) [Log Scale]',
        figsize=(10, 5.5),
        x_scale='log',
        output_path=os.path.join(out_dir, 'fig3_solver_l2_trend')
    )


def plot_fig4_iterative_hyperparams(df, out_dir):
    """Figure 4: Hyperparameter dynamics of Iterative Feedback (K, LR, Epochs)."""
    df_iter = df[df['Model'] == 'Iterative Feedback'].copy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    plot_box_comparison(
        df_iter,
        'num_models',
        'R2',
        'Dataset',
        title=r'(a) Impact of Cluster Count ($K$)',
        ylabel=r'$R^2$ Score',
        xlabel='Number of Sub-models',
        palette='pastel',
        ax=axes[0],
    )

    plot_box_comparison(
        df_iter,
        'learning_rate',
        'R2',
        'Dataset',
        title=r'(b) Impact of Learning Rate ($\alpha$)',
        ylabel='',
        xlabel='Learning Rate',
        palette='pastel',
        ax=axes[1],
    )

    plot_box_comparison(
        df_iter,
        'epochs',
        'R2',
        'Dataset',
        title='(c) Impact of Retraining Epochs',
        ylabel='',
        xlabel='Epochs',
        palette='pastel',
        ax=axes[2],
    )

    fig.suptitle('Figure 4: Hyperparameter Dynamics of the Iterative Feedback (RegHD) Paradigm', fontweight='bold', fontsize=14)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, 'fig4_iterative_hyperparams.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_fig5_dim_saturation(df, out_dir):
    """Figure 5: Verification of Hypothesis 1 (Dimensionality Saturation)."""
    df_valid = df[df['Model'] != 'Core-Algebraic'].copy()
    
    if 'Val_R2' in df_valid.columns and 'Test_R2' in df_valid.columns:
        best_idx = df_valid.groupby(['Dataset', 'Model', 'Dim'])['Val_R2'].idxmax()
        best_dim = df_valid.loc[best_idx].copy()
        y_column = 'Test_R2'
        y_label = r'Independent Test $R^2$ Score'
    else:
        best_dim = df_valid.groupby(['Dataset', 'Model', 'Dim'])['R2'].max().reset_index()
        y_column = 'R2'
        y_label = r'Maximum $R^2$ Score'

    fig, ax = plot_line_comparison(
        best_dim, 'Dim', y_column, 'Dataset',
        title='Figure 5: Verification of Hypothesis 1 (Dimensionality Saturation)',
        ylabel=y_label,
        xlabel=r'Hypervector Dimensionality ($D$)',
        palette='bright',
        figsize=(10, 6),
        output_path=os.path.join(out_dir, 'fig5_dim_saturation')
    )
    plt.close()


# =====================================================================
# 5. Main Execution Entry Point
# =====================================================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, '../configs/grid_search.yaml')
    data_dir_path = os.path.join(script_dir, '../data')
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = os.path.join(script_dir, f'../outputs/phase1_sweep/{timestamp}')
    os.makedirs(run_output_dir, exist_ok=True)
    
    csv_out_path = os.path.join(run_output_dir, f'results_{timestamp}.csv')
    timestamped_best_yaml = os.path.join(run_output_dir, f'best_params_{timestamp}.yaml')
    fig_out_dir = run_output_dir
    
    canonical_best_yaml = os.path.join(script_dir, '../configs/best_phase1_params.yaml')
    
    config = load_config(config_path)
    
    print("===============================================================")
    print("STARTING PHASE 1 DECODER HYPERPARAMETER SWEEP")
    print(f"Datasets   : {config['experiment']['datasets']}")
    print(f"Dimensions : {config['phase1']['global_hyperparams']['dim']}")
    print(f"Output Dir : {os.path.abspath(run_output_dir)}")
    print("===============================================================\n")
    
    results_df = run_experiment_phase1(config, data_dir_path)
    results_df.to_csv(csv_out_path, index=False)
    print(f"\nSweep CSV saved to: {csv_out_path}")
    
    print("\nExtracting and saving optimal hyperparameters...")
    save_best_hyperparameters(results_df, canonical_best_yaml)
    save_best_hyperparameters(results_df, timestamped_best_yaml)
    
    print("\nGenerating Phase 1 Analysis Figures...")
    plot_fig1_paradigm_comparison(results_df, fig_out_dir)
    plot_fig2_core_algebraic_details(results_df, fig_out_dir)
    plot_fig3_solver_l2_trend(results_df, fig_out_dir)
    plot_fig4_iterative_hyperparams(results_df, fig_out_dir)
    plot_fig5_dim_saturation(results_df, fig_out_dir)
    
    print(f"\n All outputs (CSV, YAML, 5 PNG Figures) successfully saved inside:")
    print(f"{os.path.abspath(run_output_dir)}\n")
