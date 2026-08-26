
import os
import sys
import yaml
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.dataset import load_and_clean_dataset, scaffold_split
from src.encoders.smiles_encoder import MoleHDSMILESEncoder
from src.models.core_algebraic import CoreAlgebraicHDRegressor
from src.models.iterative_based import IterativeFeedbackHDRegressor
from src.models.solver_based import ClosedFormSolverHDRegressor


# =====================================================================
# 1. Global Plotting Style (IEEE / ACM Publication Standard)
# =====================================================================
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'figure.autolayout': True
})


# =====================================================================
# 2. Config & Grid Utilities
# =====================================================================
def load_config(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_grid(param_dict):
    keys = param_dict.keys()
    vals = param_dict.values()
    for instance in itertools.product(*vals):
        yield dict(zip(keys, instance))


# =====================================================================
# 3. Phase 1 Hyperparameter Sweep Engine
# =====================================================================
def run_experiment_phase1(config, data_dir):
    results = []
    datasets = config['experiment']['datasets']
    global_dims = config['global_hyperparams']['dim']
    val_seed = config['experiment'].get('validation_seed', 42)
    
    core_config = config['decoders']['core_algebraic']
    solver_cfg = config['decoders']['solver_based']['l2_reg']
    iter_grid = list(generate_grid(config['decoders']['iterative_based']))
    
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

            # Scaffold split: 80% Train / 10% Valid / 10% Test
            X_tr, X_val, X_te, y_tr, y_val, y_te = scaffold_split(
                smiles_list, targets, data_HV=data_HV, 
                frac_train=0.8, frac_valid=0.1, frac_test=0.1,
                random_state=val_seed
            )
            
            # Target standardization across all partitions
            y_tr_arr = np.asarray(y_tr, dtype=np.float64).flatten()
            y_val_arr = np.asarray(y_val, dtype=np.float64).flatten()
            y_te_arr = np.asarray(y_te, dtype=np.float64).flatten()
            
            y_scaler = StandardScaler()
            y_tr_scaled = y_scaler.fit_transform(y_tr_arr.reshape(-1, 1)).flatten()
            y_val_scaled = y_scaler.transform(y_val_arr.reshape(-1, 1)).flatten()
            
            # Feature normalization (StandardScaler fit on train + L2 projection)
            x_scaler = StandardScaler()
            X_tr_scaled = x_scaler.fit_transform(X_tr)
            X_val_scaled = x_scaler.transform(X_val)
            X_te_scaled = x_scaler.transform(X_te)
            
            X_tr_scaled = normalize(X_tr_scaled, norm='l2')
            X_val_scaled = normalize(X_val_scaled, norm='l2')
            X_te_scaled = normalize(X_te_scaled, norm='l2')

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

                # Independent test evaluation (for unbiased capacity assessment)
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
# 4. Publication-Quality Plotting Functions
# =====================================================================
def plot_fig1_paradigm_comparison(df, out_dir):
    """Figure 1: Maximum validation R2 and minimum RMSE across three paradigms."""
    best_idx = df.groupby(['Dataset', 'Model'])['R2'].idxmax()
    best_df = df.loc[best_idx].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Subplot A: R^2 Score
    sns.barplot(data=best_df, x='Dataset', y='R2', hue='Model', palette='Set2', edgecolor='k', ax=axes[0])
    axes[0].set_ylim(-0.5, 0.8) 
    axes[0].axhline(0, color='black', linewidth=1.2, linestyle='--')
    axes[0].set_title(r'(a) Predictive Accuracy ($R^2 \uparrow$)', weight='bold')
    axes[0].set_ylabel(r'Max $R^2$ Score')
    
    for p in axes[0].patches:
        h = p.get_height()
        if h < -0.4:
            axes[0].annotate('Out of bounds\n(Isotropy Trap)', 
                             (p.get_x() + p.get_width() / 2., -0.35), 
                             ha='center', va='center', color='red', fontsize=10, weight='bold')
        elif h > 0:
            axes[0].annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h + 0.02), 
                             ha='center', va='bottom', fontsize=10)

    # Subplot B: RMSE
    sns.barplot(data=best_df, x='Dataset', y='RMSE', hue='Model', palette='Set2', edgecolor='k', ax=axes[1])
    axes[1].set_title(r'(b) Residual Error (RMSE $\downarrow$)', weight='bold')
    axes[1].set_ylabel('Min RMSE')
    
    for p in axes[1].patches:
        h = p.get_height()
        if h > 0:
            axes[1].annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h + 0.05), 
                             ha='center', va='bottom', fontsize=10)

    plt.suptitle('Figure 1: Performance Comparison of Classical HDC Regression Paradigms', weight='bold', fontsize=16)
    plt.savefig(os.path.join(out_dir, 'fig1_paradigm_comparison.png'))
    plt.close()


def plot_fig2_core_algebraic_details(df, out_dir):
    """Figure 2: Impact of target discretisation levels (K) on Core-Algebraic model."""
    df_core = df[df['Model'] == 'Core-Algebraic'].copy()
    agg_core = df_core.groupby(['Dataset', 'Num_Levels'])['R2'].mean().reset_index()

    g = sns.catplot(data=agg_core, x='Num_Levels', y='R2', hue='Num_Levels', col='Dataset', 
                    kind='bar', palette='pastel', edgecolor='k', height=4, aspect=1.2)
    
    g.fig.subplots_adjust(top=0.78)
    g.fig.suptitle(r'Figure 2: Impact of Target Discretisation Levels ($K$) on Core-Algebraic Paradigm' + '\n(All configurations collapse into the Isotropy Trap, yielding severe negative $R^2$)', weight='bold')
    g.set_axis_labels(r"Quantisation Levels ($K$)", r"$R^2$ Score (Negative)")
    plt.savefig(os.path.join(out_dir, 'fig2_core_algebraic_isotropy.png'))
    plt.close()


def plot_fig3_solver_l2_trend(df, out_dir):
    """Figure 3: Regularisation curve across log-spaced lambda values."""
    df_solver = df[df['Model'] == 'Closed-Form Solver'].copy()
    df_solver['L2_Reg'] = df_solver['L2_Reg'].astype(float)
    
    # Pick Dim=4000 or closest available dimension
    target_dim = 4000 if 4000 in df_solver['Dim'].values else df_solver['Dim'].unique()[0]
    df_solver_dim = df_solver[df_solver['Dim'] == target_dim]

    plt.figure(figsize=(10, 5.5))
    sns.lineplot(data=df_solver_dim, x='L2_Reg', y='R2', hue='Dataset', 
                 marker='o', linewidth=2.5, markersize=6)
    
    plt.xscale('log')
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.title(f'Figure 3: Impact of $L_2$ Regularisation ($\lambda$) on Closed-Form Solver (Dim={target_dim})', weight='bold')
    plt.ylabel(r'$R^2$ Score')
    plt.xlabel(r'$L_2$ Regularisation Coefficient ($\lambda$) [Log Scale]')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.savefig(os.path.join(out_dir, 'fig3_solver_l2_trend.png'))
    plt.close()


def plot_fig4_iterative_hyperparams(df, out_dir):
    """Figure 4: Hyperparameter dynamics of Iterative Feedback (K, LR, Epochs)."""
    df_iter = df[df['Model'] == 'Iterative Feedback'].copy()
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. Number of models / clusters
    sns.boxplot(data=df_iter, x='num_models', y='R2', hue='Dataset', palette='pastel', ax=axes[0])
    axes[0].set_title(r'(a) Impact of Cluster Count ($K$)', weight='bold')
    axes[0].set_xlabel('Number of Sub-models')
    axes[0].set_ylabel(r'$R^2$ Score')

    # 2. Learning rate
    sns.boxplot(data=df_iter, x='learning_rate', y='R2', hue='Dataset', palette='pastel', ax=axes[1])
    axes[1].set_title(r'(b) Impact of Learning Rate ($\alpha$)', weight='bold')
    axes[1].set_xlabel('Learning Rate')
    axes[1].set_ylabel('')

    # 3. Epochs
    sns.boxplot(data=df_iter, x='epochs', y='R2', hue='Dataset', palette='pastel', ax=axes[2])
    axes[2].set_title('(c) Impact of Retraining Epochs', weight='bold')
    axes[2].set_xlabel('Epochs')
    axes[2].set_ylabel('')

    plt.suptitle('Figure 4: Hyperparameter Dynamics of the Iterative Feedback (RegHD) Paradigm', weight='bold', fontsize=16)
    plt.savefig(os.path.join(out_dir, 'fig4_iterative_hyperparams.png'))
    plt.close()


def plot_fig5_dim_saturation(df, out_dir):
    """
    Figure 5: Verification of Hypothesis 1 (Dimensionality Saturation).
    Identifies the optimal hyperparameter configuration on the Validation set,
    then evaluates and plots the unbiased generalization performance on the Independent Test set.
    """
    df_valid = df[df['Model'] != 'Core-Algebraic'].copy()
    
    # Select optimal hyperparameter row via validation performance (Val_R2),
    # then report the corresponding Test_R2 to avoid maximization bias
    if 'Val_R2' in df_valid.columns and 'Test_R2' in df_valid.columns:
        best_idx = df_valid.groupby(['Dataset', 'Model', 'Dim'])['Val_R2'].idxmax()
        best_dim = df_valid.loc[best_idx].copy()
        y_column = 'Test_R2'
        y_label = r'Independent Test $R^2$ Score'
    else:
        best_dim = df_valid.groupby(['Dataset', 'Model', 'Dim'])['R2'].max().reset_index()
        y_column = 'R2'
        y_label = r'Maximum $R^2$ Score'

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=best_dim, x='Dim', y=y_column, hue='Dataset', style='Model', 
                 markers=['o', 's'], dashes=False, linewidth=2.5, markersize=8, palette='bright')
    
    plt.title('Figure 5: Verification of Hypothesis 1 (Dimensionality Saturation)', weight='bold', fontsize=14)
    plt.ylabel(y_label)
    plt.xlabel(r'Hypervector Dimensionality ($D$)')
    
    all_dims = sorted(df['Dim'].unique().tolist())
    plt.xticks(all_dims, labels=[str(d) for d in all_dims], rotation=30, ha="right")
    
    plt.legend(title='Dataset & Paradigm', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'fig5_dim_saturation.png'))
    plt.close()


# =====================================================================
# 5. Main Execution Entry Point
# =====================================================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, '../configs/grid_search.yaml')
    data_dir_path = os.path.join(script_dir, '../data')
    
    # Generate timestamp for output versioning
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    csv_out_path = os.path.join(script_dir, f'../outputs/phase1_sweep_results_{timestamp}.csv')
    fig_out_dir = os.path.join(script_dir, f'../outputs/figures/phase1_sweep/{timestamp}')
    
    os.makedirs(os.path.dirname(csv_out_path), exist_ok=True)
    os.makedirs(fig_out_dir, exist_ok=True)
    
    config = load_config(config_path)
    
    print("===============================================================")
    print("STARTING PHASE 1 DECODER HYPERPARAMETER SWEEP")
    print(f"Datasets   : {config['experiment']['datasets']}")
    print(f"Dimensions : {config['global_hyperparams']['dim']}")
    print(f"Timestamp  : {timestamp}")
    print("===============================================================\n")
    
    results_df = run_experiment_phase1(config, data_dir_path)
    results_df.to_csv(csv_out_path, index=False)
    print(f"\nSweep completed. Results saved to: {csv_out_path}")
    
    print("\nGenerating Phase 1 Analysis Figures...")
    plot_fig1_paradigm_comparison(results_df, fig_out_dir)
    plot_fig2_core_algebraic_details(results_df, fig_out_dir)
    plot_fig3_solver_l2_trend(results_df, fig_out_dir)
    plot_fig4_iterative_hyperparams(results_df, fig_out_dir)
    plot_fig5_dim_saturation(results_df, fig_out_dir)
    
    print(f"All 5 figures successfully generated in: {os.path.abspath(fig_out_dir)}\n")

# import os
# import sys
# import yaml
# import itertools
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.preprocessing import StandardScaler, normalize
# from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# from datetime import datetime

# # Add project root to sys.path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# from src.utils.dataset import load_and_clean_dataset, scaffold_split
# from src.encoders.smiles_encoder import MoleHDSMILESEncoder
# from src.models.core_algebraic import CoreAlgebraicHDRegressor
# from src.models.iterative_based import IterativeFeedbackHDRegressor
# from src.models.solver_based import ClosedFormSolverHDRegressor


# # =====================================================================
# # 1. Global Plotting Style (IEEE / ACM Publication Standard)
# # =====================================================================
# sns.set_theme(style="whitegrid", context="paper")
# plt.rcParams.update({
#     'font.family': 'serif',
#     'font.size': 12,
#     'axes.labelsize': 13,
#     'axes.titlesize': 14,
#     'legend.fontsize': 11,
#     'xtick.labelsize': 11,
#     'ytick.labelsize': 11,
#     'figure.dpi': 300,
#     'savefig.dpi': 300,
#     'figure.autolayout': True
# })


# # =====================================================================
# # 2. Config & Grid Utilities
# # =====================================================================
# def load_config(yaml_path):
#     with open(yaml_path, "r", encoding="utf-8") as f:
#         return yaml.safe_load(f)


# def generate_grid(param_dict):
#     keys = param_dict.keys()
#     vals = param_dict.values()
#     for instance in itertools.product(*vals):
#         yield dict(zip(keys, instance))


# # =====================================================================
# # 3. Phase 1 Hyperparameter Sweep Engine
# # =====================================================================
# def run_experiment_phase1(config, data_dir):
#     results = []
#     datasets = config['experiment']['datasets']
#     global_dims = config['global_hyperparams']['dim']
#     val_seed = config['experiment'].get('validation_seed', 42)
    
#     core_config = config['decoders']['core_algebraic']
#     solver_cfg = config['decoders']['solver_based']['l2_reg']
#     iter_grid = list(generate_grid(config['decoders']['iterative_based']))
    
#     # Generate 50 log-spaced lambda values from 10^-1 to 10^6
#     l2_regs = np.logspace(solver_cfg['min_exp'], solver_cfg['max_exp'], solver_cfg['num_steps']).tolist()

#     for dataset in datasets:
#         dataset_name = dataset.lower().strip()
#         print(f"\n================ Loading & Cleaning {dataset_name.upper()} ================")
#         smiles_list, targets = load_and_clean_dataset(dataset_name, data_dir=data_dir)

#         for dim in global_dims:
#             print(f"\n--- Evaluating Dimension D={dim} on {dataset_name.upper()} ---")
            
#             # Encode molecular hypervectors via SMILES 1D encoder
#             encoder = MoleHDSMILESEncoder(dim=dim, gramsize=3, random_state=val_seed)
#             data_HV = encoder.encode(smiles_list)

#             # Scaffold split: 80% Train / 10% Valid / 10% Test
#             X_tr, X_val, X_te, y_tr, y_val, y_te = scaffold_split(
#                 smiles_list, targets, data_HV=data_HV, 
#                 frac_train=0.8, frac_valid=0.1, frac_test=0.1,
#                 random_state=val_seed
#             )
            
#             # Standardize targets
#             y_tr_arr = np.asarray(y_tr, dtype=np.float64).flatten()
#             y_val_arr = np.asarray(y_val, dtype=np.float64).flatten()
            
#             y_scaler = StandardScaler()
#             y_tr_scaled = y_scaler.fit_transform(y_tr_arr.reshape(-1, 1)).flatten()
#             y_val_scaled = y_scaler.transform(y_val_arr.reshape(-1, 1)).flatten()
            
#             # Standardize features and project onto L2 hypersphere
#             x_scaler = StandardScaler()
#             X_tr_scaled = x_scaler.fit_transform(X_tr)
#             X_val_scaled = x_scaler.transform(X_val)
            
#             X_tr_scaled = normalize(X_tr_scaled, norm='l2')
#             X_val_scaled = normalize(X_val_scaled, norm='l2')

#             # ---------------------------------------------------------
#             # Paradigm A: Core-Algebraic (Baseline)
#             # ---------------------------------------------------------
#             for k in core_config['num_levels']:
#                 model = CoreAlgebraicHDRegressor(num_levels=k, seed=val_seed)
#                 model.fit(X_tr_scaled, y_tr_scaled)
                
#                 y_pred_scaled = model.predict(X_val_scaled)
#                 y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                
#                 results.append({
#                     'Dataset': dataset_name.upper(), 'Model': 'Core-Algebraic', 'Dim': dim,
#                     'Num_Levels': k,
#                     'RMSE': float(np.sqrt(mean_squared_error(y_val_arr, y_pred))),
#                     'MAE': float(mean_absolute_error(y_val_arr, y_pred)),
#                     'R2': float(r2_score(y_val_arr, y_pred))
#                 })

#             # ---------------------------------------------------------
#             # Paradigm B: Closed-form Solver (FLASH)
#             # ---------------------------------------------------------
#             for l2 in l2_regs:
#                 model = ClosedFormSolverHDRegressor(l2_reg=l2)
#                 model.fit(X_tr_scaled, y_tr_scaled)
                
#                 y_pred_scaled = model.predict(X_val_scaled)
#                 y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                
#                 results.append({
#                     'Dataset': dataset_name.upper(), 'Model': 'Closed-Form Solver', 'Dim': dim,
#                     'L2_Reg': float(l2),
#                     'RMSE': float(np.sqrt(mean_squared_error(y_val_arr, y_pred))),
#                     'MAE': float(mean_absolute_error(y_val_arr, y_pred)),
#                     'R2': float(r2_score(y_val_arr, y_pred))
#                 })

#             # ---------------------------------------------------------
#             # Paradigm C: Iterative Feedback (RegHD)
#             # ---------------------------------------------------------
#             for params in iter_grid:
#                 c_lr = params['learning_rate'] * 10
#                 model = IterativeFeedbackHDRegressor(
#                     num_models=params['num_models'],
#                     learning_rate=params['learning_rate'],
#                     cluster_lr=c_lr,
#                     epochs=params['epochs']
#                 )
#                 model.fit(X_tr_scaled, y_tr_scaled)
                
#                 y_pred_scaled = model.predict(X_val_scaled)
#                 y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                
#                 results.append({
#                     'Dataset': dataset_name.upper(), 'Model': 'Iterative Feedback', 'Dim': dim,
#                     **params,
#                     'RMSE': float(np.sqrt(mean_squared_error(y_val_arr, y_pred))),
#                     'MAE': float(mean_absolute_error(y_val_arr, y_pred)),
#                     'R2': float(r2_score(y_val_arr, y_pred))
#                 })

#     return pd.DataFrame(results)


# # =====================================================================
# # 4. Publication-Quality Plotting Functions
# # =====================================================================
# def plot_fig1_paradigm_comparison(df, out_dir):
#     """Figure 1: Maximum validation R2 and minimum RMSE across three paradigms."""
#     best_idx = df.groupby(['Dataset', 'Model'])['R2'].idxmax()
#     best_df = df.loc[best_idx].copy()

#     fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
#     # Subplot A: R^2 Score
#     sns.barplot(data=best_df, x='Dataset', y='R2', hue='Model', palette='Set2', edgecolor='k', ax=axes[0])
#     axes[0].set_ylim(-0.5, 0.8) 
#     axes[0].axhline(0, color='black', linewidth=1.2, linestyle='--')
#     axes[0].set_title(r'(a) Predictive Accuracy ($R^2 \uparrow$)', weight='bold')
#     axes[0].set_ylabel(r'Max $R^2$ Score')
    
#     for p in axes[0].patches:
#         h = p.get_height()
#         if h < -0.4:
#             axes[0].annotate('Out of bounds\n(Isotropy Trap)', 
#                              (p.get_x() + p.get_width() / 2., -0.35), 
#                              ha='center', va='center', color='red', fontsize=10, weight='bold')
#         elif h > 0:
#             axes[0].annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h + 0.02), 
#                              ha='center', va='bottom', fontsize=10)

#     # Subplot B: RMSE
#     sns.barplot(data=best_df, x='Dataset', y='RMSE', hue='Model', palette='Set2', edgecolor='k', ax=axes[1])
#     axes[1].set_title(r'(b) Residual Error (RMSE $\downarrow$)', weight='bold')
#     axes[1].set_ylabel('Min RMSE')
    
#     for p in axes[1].patches:
#         h = p.get_height()
#         if h > 0:
#             axes[1].annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h + 0.05), 
#                              ha='center', va='bottom', fontsize=10)

#     plt.suptitle('Figure 1: Performance Comparison of Classical HDC Regression Paradigms', weight='bold', fontsize=16)
#     plt.savefig(os.path.join(out_dir, 'fig1_paradigm_comparison.png'))
#     plt.close()


# def plot_fig2_core_algebraic_details(df, out_dir):
#     """Figure 2: Impact of target discretisation levels (K) on Core-Algebraic model."""
#     df_core = df[df['Model'] == 'Core-Algebraic'].copy()
#     agg_core = df_core.groupby(['Dataset', 'Num_Levels'])['R2'].mean().reset_index()

#     g = sns.catplot(data=agg_core, x='Num_Levels', y='R2', hue='Num_Levels', col='Dataset', 
#                     kind='bar', palette='pastel', edgecolor='k', height=4, aspect=1.2)
    
#     g.fig.subplots_adjust(top=0.85)
#     g.fig.suptitle(r'Figure 2: Impact of Target Discretisation Levels ($K$) on Core-Algebraic Paradigm' + '\n(All configurations collapse into the Isotropy Trap, yielding severe negative $R^2$)', weight='bold')
#     g.set_axis_labels(r"Quantisation Levels ($K$)", r"$R^2$ Score (Negative)")
#     plt.savefig(os.path.join(out_dir, 'fig2_core_algebraic_isotropy.png'))
#     plt.close()


# def plot_fig3_solver_l2_trend(df, out_dir):
#     """Figure 3: Regularisation curve across log-spaced lambda values."""
#     df_solver = df[df['Model'] == 'Closed-Form Solver'].copy()
#     df_solver['L2_Reg'] = df_solver['L2_Reg'].astype(float)
    
#     # Pick Dim=4000 or closest available dimension
#     target_dim = 4000 if 4000 in df_solver['Dim'].values else df_solver['Dim'].unique()[0]
#     df_solver_dim = df_solver[df_solver['Dim'] == target_dim]

#     plt.figure(figsize=(10, 5.5))
#     sns.lineplot(data=df_solver_dim, x='L2_Reg', y='R2', hue='Dataset', 
#                  marker='o', linewidth=2.5, markersize=6)
    
#     plt.xscale('log')
#     plt.axhline(0, color='gray', linestyle='--', linewidth=1)
#     plt.title(f'Figure 3: Impact of $L_2$ Regularisation ($\lambda$) on Closed-Form Solver (Dim={target_dim})', weight='bold')
#     plt.ylabel(r'$R^2$ Score')
#     plt.xlabel(r'$L_2$ Regularisation Coefficient ($\lambda$) [Log Scale]')
#     plt.grid(True, which="both", ls="-", alpha=0.2)
#     plt.savefig(os.path.join(out_dir, 'fig3_solver_l2_trend.png'))
#     plt.close()


# def plot_fig4_iterative_hyperparams(df, out_dir):
#     """Figure 4: Hyperparameter dynamics of Iterative Feedback (K, LR, Epochs)."""
#     df_iter = df[df['Model'] == 'Iterative Feedback'].copy()
    
#     fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
#     # 1. Number of models / clusters
#     sns.boxplot(data=df_iter, x='num_models', y='R2', hue='Dataset', palette='pastel', ax=axes[0])
#     axes[0].set_title(r'(a) Impact of Cluster Count ($K$)', weight='bold')
#     axes[0].set_xlabel('Number of Sub-models')
#     axes[0].set_ylabel(r'$R^2$ Score')

#     # 2. Learning rate
#     sns.boxplot(data=df_iter, x='learning_rate', y='R2', hue='Dataset', palette='pastel', ax=axes[1])
#     axes[1].set_title(r'(b) Impact of Learning Rate ($\alpha$)', weight='bold')
#     axes[1].set_xlabel('Learning Rate')
#     axes[1].set_ylabel('')

#     # 3. Epochs
#     sns.boxplot(data=df_iter, x='epochs', y='R2', hue='Dataset', palette='pastel', ax=axes[2])
#     axes[2].set_title('(c) Impact of Retraining Epochs', weight='bold')
#     axes[2].set_xlabel('Epochs')
#     axes[2].set_ylabel('')

#     plt.suptitle('Figure 4: Hyperparameter Dynamics of the Iterative Feedback (RegHD) Paradigm', weight='bold', fontsize=16)
#     plt.savefig(os.path.join(out_dir, 'fig4_iterative_hyperparams.png'))
#     plt.close()


# def plot_fig5_dim_saturation(df, out_dir):
#     """Figure 5: Dimensionality saturation effect verification (Hypothesis 1)."""
#     df_valid = df[df['Model'] != 'Core-Algebraic'].copy()
#     best_dim = df_valid.groupby(['Dataset', 'Model', 'Dim'])['R2'].max().reset_index()

#     plt.figure(figsize=(10, 6))
#     sns.lineplot(data=best_dim, x='Dim', y='R2', hue='Dataset', style='Model', 
#                  markers=['o', 's'], dashes=False, linewidth=2.5, markersize=8, palette='bright')
    
#     plt.title('Figure 5: Verification of Hypothesis 1 (Dimensionality Saturation)', weight='bold', fontsize=14)
#     plt.ylabel(r'Maximum $R^2$ Score')
#     plt.xlabel(r'Hypervector Dimensionality ($D$)')
    
#     all_dims = sorted(df['Dim'].unique().tolist())
#     plt.xticks(all_dims, labels=[str(d) for d in all_dims], rotation=30, ha="right")
    
#     plt.legend(title='Dataset & Paradigm', bbox_to_anchor=(1.05, 1), loc='upper left')
#     plt.tight_layout()
#     plt.savefig(os.path.join(out_dir, 'fig5_dim_saturation.png'))
#     plt.close()
    
# # =====================================================================
# # 5. Main Execution Entry Point
# # =====================================================================
# if __name__ == "__main__":
#     script_dir = os.path.dirname(os.path.abspath(__file__))
#     config_path = os.path.join(script_dir, '../configs/grid_search.yaml')
#     data_dir_path = os.path.join(script_dir, '../data')
    
#     # Generate timestamp for output versioning
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
#     csv_out_path = os.path.join(script_dir, f'../outputs/phase1_sweep_results_{timestamp}.csv')
#     fig_out_dir = os.path.join(script_dir, f'../outputs/figures/phase1_sweep/{timestamp}')
    
#     os.makedirs(os.path.dirname(csv_out_path), exist_ok=True)
#     os.makedirs(fig_out_dir, exist_ok=True)
    
#     config = load_config(config_path)
    
#     print("===============================================================")
#     print("STARTING PHASE 1 DECODER HYPERPARAMETER SWEEP")
#     print(f"Datasets   : {config['experiment']['datasets']}")
#     print(f"Dimensions : {config['global_hyperparams']['dim']}")
#     print(f"Timestamp  : {timestamp}")
#     print("===============================================================\n")
    
#     results_df = run_experiment_phase1(config, data_dir_path)
#     results_df.to_csv(csv_out_path, index=False)
#     print(f"\nSweep completed. Results saved to: {csv_out_path}")
    
#     print("\nGenerating Phase 1 Analysis Figures...")
#     plot_fig1_paradigm_comparison(results_df, fig_out_dir)
#     plot_fig2_core_algebraic_details(results_df, fig_out_dir)
#     plot_fig3_solver_l2_trend(results_df, fig_out_dir)
#     plot_fig4_iterative_hyperparams(results_df, fig_out_dir)
#     plot_fig5_dim_saturation(results_df, fig_out_dir)
    
#     print(f"All 5 figures successfully generated in: {os.path.abspath(fig_out_dir)}\n")


# import os
# import sys
# import yaml
# import itertools
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.preprocessing import StandardScaler, normalize
# from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# from datetime import datetime

# # Add project root to sys.path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# from src.utils.dataset import load_and_clean_dataset, scaffold_split
# from src.encoders.smiles_encoder import MoleHDSMILESEncoder
# from src.models.core_algebraic import CoreAlgebraicHDRegressor
# from src.models.iterative_based import IterativeFeedbackHDRegressor
# from src.models.solver_based import ClosedFormSolverHDRegressor


# # =====================================================================
# # 1. Global Plotting Style (IEEE / ACM Publication Standard)
# # =====================================================================
# sns.set_theme(style="whitegrid", context="paper")
# plt.rcParams.update({
#     'font.family': 'serif',
#     'font.size': 12,
#     'axes.labelsize': 13,
#     'axes.titlesize': 14,
#     'legend.fontsize': 11,
#     'xtick.labelsize': 11,
#     'ytick.labelsize': 11,
#     'figure.dpi': 300,
#     'savefig.dpi': 300,
#     'figure.autolayout': True
# })


# # =====================================================================
# # 2. Config & Grid Utilities
# # =====================================================================
# def load_config(yaml_path):
#     with open(yaml_path, "r", encoding="utf-8") as f:
#         return yaml.safe_load(f)


# def generate_grid(param_dict):
#     keys = param_dict.keys()
#     vals = param_dict.values()
#     for instance in itertools.product(*vals):
#         yield dict(zip(keys, instance))


# # =====================================================================
# # 3. Phase 1 Hyperparameter Sweep Engine
# # =====================================================================
# def run_experiment_phase1(config, data_dir):
#     results = []
#     datasets = config['experiment']['datasets']
#     global_dims = config['global_hyperparams']['dim']
#     val_seed = config['experiment'].get('validation_seed', 42)
    
#     core_config = config['decoders']['core_algebraic']
#     solver_cfg = config['decoders']['solver_based']['l2_reg']
#     iter_grid = list(generate_grid(config['decoders']['iterative_based']))
    
#     # Generate 50 log-spaced lambda values from 10^-1 to 10^6
#     l2_regs = np.logspace(solver_cfg['min_exp'], solver_cfg['max_exp'], solver_cfg['num_steps']).tolist()

#     for dataset in datasets:
#         dataset_name = dataset.lower().strip()
#         print(f"\n================ Loading & Cleaning {dataset_name.upper()} ================")
#         smiles_list, targets = load_and_clean_dataset(dataset_name, data_dir=data_dir)

#         for dim in global_dims:
#             print(f"\n--- Evaluating Dimension D={dim} on {dataset_name.upper()} ---")
            
#             # Encode molecular hypervectors via SMILES 1D encoder
#             encoder = MoleHDSMILESEncoder(dim=dim, gramsize=3, random_state=val_seed)
#             data_HV = encoder.encode(smiles_list)

#             # Scaffold split: 80% Train / 10% Valid / 10% Test
#             X_tr, X_val, X_te, y_tr, y_val, y_te = scaffold_split(
#                 smiles_list, targets, data_HV=data_HV, 
#                 frac_train=0.8, frac_valid=0.1, frac_test=0.1,
#                 random_state=val_seed
#             )
            
#             # Standardize targets
#             y_tr_arr = np.asarray(y_tr, dtype=np.float64).flatten()
#             y_val_arr = np.asarray(y_val, dtype=np.float64).flatten()
            
#             y_scaler = StandardScaler()
#             y_tr_scaled = y_scaler.fit_transform(y_tr_arr.reshape(-1, 1)).flatten()
#             y_val_scaled = y_scaler.transform(y_val_arr.reshape(-1, 1)).flatten()
            
#             # Standardize features and project onto L2 hypersphere
#             x_scaler = StandardScaler()
#             X_tr_scaled = x_scaler.fit_transform(X_tr)
#             X_val_scaled = x_scaler.transform(X_val)
            
#             X_tr_scaled = normalize(X_tr_scaled, norm='l2')
#             X_val_scaled = normalize(X_val_scaled, norm='l2')

#             # ---------------------------------------------------------
#             # Paradigm A: Core-Algebraic (Baseline)
#             # ---------------------------------------------------------
#             for k in core_config['num_levels']:
#                 model = CoreAlgebraicHDRegressor(num_levels=k, seed=val_seed)
#                 model.fit(X_tr_scaled, y_tr_scaled)
                
#                 y_pred_scaled = model.predict(X_val_scaled)
#                 y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                
#                 results.append({
#                     'Dataset': dataset_name.upper(), 'Model': 'Core-Algebraic', 'Dim': dim,
#                     'Num_Levels': k,
#                     'RMSE': float(np.sqrt(mean_squared_error(y_val_arr, y_pred))),
#                     'MAE': float(mean_absolute_error(y_val_arr, y_pred)),
#                     'R2': float(r2_score(y_val_arr, y_pred))
#                 })

#             # ---------------------------------------------------------
#             # Paradigm B: Closed-form Solver (FLASH)
#             # ---------------------------------------------------------
#             for l2 in l2_regs:
#                 model = ClosedFormSolverHDRegressor(l2_reg=l2)
#                 model.fit(X_tr_scaled, y_tr_scaled)
                
#                 y_pred_scaled = model.predict(X_val_scaled)
#                 y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                
#                 results.append({
#                     'Dataset': dataset_name.upper(), 'Model': 'Closed-Form Solver', 'Dim': dim,
#                     'L2_Reg': float(l2),
#                     'RMSE': float(np.sqrt(mean_squared_error(y_val_arr, y_pred))),
#                     'MAE': float(mean_absolute_error(y_val_arr, y_pred)),
#                     'R2': float(r2_score(y_val_arr, y_pred))
#                 })

#             # ---------------------------------------------------------
#             # Paradigm C: Iterative Feedback (RegHD)
#             # ---------------------------------------------------------
#             for params in iter_grid:
#                 c_lr = params['learning_rate'] * 10
#                 model = IterativeFeedbackHDRegressor(
#                     num_models=params['num_models'],
#                     learning_rate=params['learning_rate'],
#                     cluster_lr=c_lr,
#                     epochs=params['epochs']
#                 )
#                 model.fit(X_tr_scaled, y_tr_scaled)
                
#                 y_pred_scaled = model.predict(X_val_scaled)
#                 y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                
#                 results.append({
#                     'Dataset': dataset_name.upper(), 'Model': 'Iterative Feedback', 'Dim': dim,
#                     **params,
#                     'RMSE': float(np.sqrt(mean_squared_error(y_val_arr, y_pred))),
#                     'MAE': float(mean_absolute_error(y_val_arr, y_pred)),
#                     'R2': float(r2_score(y_val_arr, y_pred))
#                 })

#     return pd.DataFrame(results)


# # =====================================================================
# # 4. Publication-Quality Plotting Functions
# # =====================================================================
# def plot_fig1_paradigm_comparison(df, out_dir):
#     """Figure 1: Maximum validation R2 and minimum RMSE across three paradigms."""
#     best_idx = df.groupby(['Dataset', 'Model'])['R2'].idxmax()
#     best_df = df.loc[best_idx].copy()

#     fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
#     # Subplot A: R^2 Score
#     sns.barplot(data=best_df, x='Dataset', y='R2', hue='Model', palette='Set2', edgecolor='k', ax=axes[0])
#     axes[0].set_ylim(-0.5, 0.8) 
#     axes[0].axhline(0, color='black', linewidth=1.2, linestyle='--')
#     axes[0].set_title(r'(a) Predictive Accuracy ($R^2 \uparrow$)', weight='bold')
#     axes[0].set_ylabel(r'Max $R^2$ Score')
    
#     for p in axes[0].patches:
#         h = p.get_height()
#         if h < -0.4:
#             axes[0].annotate('Out of bounds\n(Isotropy Trap)', 
#                              (p.get_x() + p.get_width() / 2., -0.35), 
#                              ha='center', va='center', color='red', fontsize=10, weight='bold')
#         elif h > 0:
#             axes[0].annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h + 0.02), 
#                              ha='center', va='bottom', fontsize=10)

#     # Subplot B: RMSE
#     sns.barplot(data=best_df, x='Dataset', y='RMSE', hue='Model', palette='Set2', edgecolor='k', ax=axes[1])
#     axes[1].set_title(r'(b) Residual Error (RMSE $\downarrow$)', weight='bold')
#     axes[1].set_ylabel('Min RMSE')
    
#     for p in axes[1].patches:
#         h = p.get_height()
#         if h > 0:
#             axes[1].annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h + 0.05), 
#                              ha='center', va='bottom', fontsize=10)

#     plt.suptitle('Figure 1: Performance Comparison of Classical HDC Regression Paradigms', weight='bold', fontsize=16)
#     plt.savefig(os.path.join(out_dir, 'fig1_paradigm_comparison.png'))
#     plt.close()


# def plot_fig2_core_algebraic_details(df, out_dir):
#     """Figure 2: Impact of target discretisation levels (K) on Core-Algebraic model."""
#     df_core = df[df['Model'] == 'Core-Algebraic'].copy()
#     agg_core = df_core.groupby(['Dataset', 'Num_Levels'])['R2'].mean().reset_index()

#     g = sns.catplot(data=agg_core, x='Num_Levels', y='R2', hue='Num_Levels', col='Dataset', 
#                     kind='bar', palette='pastel', edgecolor='k', height=4, aspect=1.2)
    
#     g.fig.subplots_adjust(top=0.85)
#     g.fig.suptitle(r'Figure 2: Impact of Target Discretisation Levels ($K$) on Core-Algebraic Paradigm' + '\n(All configurations collapse into the Isotropy Trap, yielding severe negative $R^2$)', weight='bold')
#     g.set_axis_labels(r"Quantisation Levels ($K$)", r"$R^2$ Score (Negative)")
#     plt.savefig(os.path.join(out_dir, 'fig2_core_algebraic_isotropy.png'))
#     plt.close()


# def plot_fig3_solver_l2_trend(df, out_dir):
#     """Figure 3: Regularisation curve across log-spaced lambda values."""
#     df_solver = df[df['Model'] == 'Closed-Form Solver'].copy()
#     df_solver['L2_Reg'] = df_solver['L2_Reg'].astype(float)
    
#     # Pick Dim=4000 or closest available dimension
#     target_dim = 4000 if 4000 in df_solver['Dim'].values else df_solver['Dim'].unique()[0]
#     df_solver_dim = df_solver[df_solver['Dim'] == target_dim]

#     plt.figure(figsize=(10, 5.5))
#     sns.lineplot(data=df_solver_dim, x='L2_Reg', y='R2', hue='Dataset', 
#                  marker='o', linewidth=2.5, markersize=6)
    
#     plt.xscale('log')
#     plt.axhline(0, color='gray', linestyle='--', linewidth=1)
#     plt.title(f'Figure 3: Impact of $L_2$ Regularisation ($\lambda$) on Closed-Form Solver (Dim={target_dim})', weight='bold')
#     plt.ylabel(r'$R^2$ Score')
#     plt.xlabel(r'$L_2$ Regularisation Coefficient ($\lambda$) [Log Scale]')
#     plt.grid(True, which="both", ls="-", alpha=0.2)
#     plt.savefig(os.path.join(out_dir, 'fig3_solver_l2_trend.png'))
#     plt.close()


# def plot_fig4_iterative_hyperparams(df, out_dir):
#     """Figure 4: Hyperparameter dynamics of Iterative Feedback (K, LR, Epochs)."""
#     df_iter = df[df['Model'] == 'Iterative Feedback'].copy()
    
#     fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
#     # 1. Number of models / clusters
#     sns.boxplot(data=df_iter, x='num_models', y='R2', hue='Dataset', palette='pastel', ax=axes[0])
#     axes[0].set_title(r'(a) Impact of Cluster Count ($K$)', weight='bold')
#     axes[0].set_xlabel('Number of Sub-models')
#     axes[0].set_ylabel(r'$R^2$ Score')

#     # 2. Learning rate
#     sns.boxplot(data=df_iter, x='learning_rate', y='R2', hue='Dataset', palette='pastel', ax=axes[1])
#     axes[1].set_title(r'(b) Impact of Learning Rate ($\alpha$)', weight='bold')
#     axes[1].set_xlabel('Learning Rate')
#     axes[1].set_ylabel('')

#     # 3. Epochs
#     sns.boxplot(data=df_iter, x='epochs', y='R2', hue='Dataset', palette='pastel', ax=axes[2])
#     axes[2].set_title('(c) Impact of Retraining Epochs', weight='bold')
#     axes[2].set_xlabel('Epochs')
#     axes[2].set_ylabel('')

#     plt.suptitle('Figure 4: Hyperparameter Dynamics of the Iterative Feedback (RegHD) Paradigm', weight='bold', fontsize=16)
#     plt.savefig(os.path.join(out_dir, 'fig4_iterative_hyperparams.png'))
#     plt.close()


# def plot_fig5_dim_saturation(df, out_dir):
#     """Figure 5: Dimensionality saturation effect verification (Hypothesis 1)."""
#     df_valid = df[df['Model'] != 'Core-Algebraic'].copy()
#     best_dim = df_valid.groupby(['Dataset', 'Model', 'Dim'])['R2'].max().reset_index()

#     plt.figure(figsize=(10, 6))
#     sns.lineplot(data=best_dim, x='Dim', y='R2', hue='Dataset', style='Model', 
#                  markers=['o', 's'], dashes=False, linewidth=2.5, markersize=8, palette='bright')
    
#     plt.title('Figure 5: Verification of Hypothesis 1 (Dimensionality Saturation)', weight='bold', fontsize=14)
#     plt.ylabel(r'Maximum $R^2$ Score')
#     plt.xlabel(r'Hypervector Dimensionality ($D$)')
    
#     all_dims = sorted(df['Dim'].unique().tolist())
#     plt.xticks(all_dims, labels=[str(d) for d in all_dims], rotation=30, ha="right")
    
#     plt.legend(title='Dataset & Paradigm', bbox_to_anchor=(1.05, 1), loc='upper left')
#     plt.tight_layout()
#     plt.savefig(os.path.join(out_dir, 'fig5_dim_saturation.png'))
#     plt.close()
    
# # =====================================================================
# # 5. Main Execution Entry Point
# # =====================================================================
# if __name__ == "__main__":
#     script_dir = os.path.dirname(os.path.abspath(__file__))
#     config_path = os.path.join(script_dir, '../configs/grid_search.yaml')
#     data_dir_path = os.path.join(script_dir, '../data')
    
#     # Generate timestamp for output versioning
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
#     csv_out_path = os.path.join(script_dir, f'../outputs/phase1_sweep_results_{timestamp}.csv')
#     fig_out_dir = os.path.join(script_dir, f'../outputs/figures/phase1_sweep/{timestamp}')
    
#     os.makedirs(os.path.dirname(csv_out_path), exist_ok=True)
#     os.makedirs(fig_out_dir, exist_ok=True)
    
#     config = load_config(config_path)
    
#     print("===============================================================")
#     print("STARTING PHASE 1 DECODER HYPERPARAMETER SWEEP")
#     print(f"Datasets   : {config['experiment']['datasets']}")
#     print(f"Dimensions : {config['global_hyperparams']['dim']}")
#     print(f"Timestamp  : {timestamp}")
#     print("===============================================================\n")
    
#     results_df = run_experiment_phase1(config, data_dir_path)
#     results_df.to_csv(csv_out_path, index=False)
#     print(f"\nSweep completed. Results saved to: {csv_out_path}")
    
#     print("\nGenerating Phase 1 Analysis Figures...")
#     plot_fig1_paradigm_comparison(results_df, fig_out_dir)
#     plot_fig2_core_algebraic_details(results_df, fig_out_dir)
#     plot_fig3_solver_l2_trend(results_df, fig_out_dir)
#     plot_fig4_iterative_hyperparams(results_df, fig_out_dir)
#     plot_fig5_dim_saturation(results_df, fig_out_dir)
    
#     print(f"All 5 figures successfully generated in: {os.path.abspath(fig_out_dir)}\n")