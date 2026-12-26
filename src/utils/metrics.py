import numpy as np
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def calculate_regression_metrics(y_true, y_pred):
    """
    Computes standard regression evaluation metrics between ground truth and predictions.
    
    Args:
        y_true (array-like): Ground truth continuous target values.
        y_pred (array-like): Predicted continuous values from the HDC regression model.
        
    Returns:
        dict: A dictionary containing R2, RMSE, and MAE scores.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    return {
        "r2": float(r2),
        "rmse": float(rmse),
        "mae": float(mae)
    }


def aggregate_seeded_runs(metrics_list):
    """
    Aggregates evaluation metrics across multiple random seeded runs (n >= 5).
    
    Args:
        metrics_list (list of dict): List containing metric dictionaries from each run.
        
    Returns:
        dict: Summary containing mean and standard deviation for each metric.
    """
    keys = metrics_list[0].keys()
    summary = {}
    
    for key in keys:
        values = [m[key] for m in metrics_list]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
        summary[f"{key}_all"] = values
        
    return summary


def compute_wilcoxon_signed_rank(errors_model_a, errors_model_b, alternative="two-sided"):
    """
    Performs Wilcoxon Signed-Rank test on paired absolute prediction errors
    between two regression paradigms evaluated on the same benchmark.
    
    Args:
        errors_model_a (array-like): Absolute errors from Model A (e.g. Solver).
        errors_model_b (array-like): Absolute errors from Model B (e.g. Iterative).
        alternative (str): 'two-sided', 'less' (testing if Error_A < Error_B), or 'greater'.
        
    Returns:
        dict: Statistical test results including Wilcoxon statistic, p-value, and hypothesis outcome.
    """
    errors_a = np.abs(np.asarray(errors_model_a).flatten())
    errors_b = np.abs(np.asarray(errors_model_b).flatten())
    
    # make sure the paired error vectors have the same length
    if len(errors_a) != len(errors_b):
        raise ValueError("Paired error vectors must have the same length.")
    
    # Filter out cases where the difference is zero to avoid division by zero errors
    if np.all(errors_a == errors_b):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_at_0_05": False,
            "hypothesis_rejected": False,
            "mean_abs_error_a": float(np.mean(errors_a)),
            "mean_abs_error_b": float(np.mean(errors_b))
        }
        
    w_stat, p_value = stats.wilcoxon(errors_a, errors_b, alternative=alternative, zero_method='wilcox')
    is_significant = p_value < 0.05
    
    return {
        "statistic": float(w_stat),
        "p_value": float(p_value),
        "significant_at_0_05": bool(is_significant),
        "hypothesis_rejected": bool(is_significant),
        "mean_abs_error_a": float(np.mean(errors_a)),
        "mean_abs_error_b": float(np.mean(errors_b))
    }


def holm_bonferroni_correction(p_values, alpha=0.05):
    """
    Applies Holm-Bonferroni correction to a family of p-values.

    Args:
        p_values (array-like): List/array of raw p-values.
        alpha (float): Family-wise significance level.

    Returns:
        dict: Correction package with adjusted p-values and rejection flags.
    """
    p_values = np.asarray(p_values, dtype=np.float64).flatten()
    m = len(p_values)
    if m == 0:
        return {
            "alpha": float(alpha),
            "raw_p_values": [],
            "adjusted_p_values": [],
            "reject_flags": [],
            "any_significant": False,
            "all_significant": False,
        }

    order = np.argsort(p_values)
    ordered = p_values[order]

    adjusted_ordered = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i, p in enumerate(ordered):
        adj = (m - i) * p
        running_max = max(running_max, adj)
        adjusted_ordered[i] = min(1.0, running_max)

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_ordered
    reject_flags = adjusted < alpha

    return {
        "alpha": float(alpha),
        "raw_p_values": p_values.tolist(),
        "adjusted_p_values": adjusted.tolist(),
        "reject_flags": reject_flags.tolist(),
        "any_significant": bool(np.any(reject_flags)),
        "all_significant": bool(np.all(reject_flags)),
    }

def format_metrics_summary(summary_dict, model_name="Model", dataset_name="ESOL"):
    """
    Formats the aggregated statistical performance into a standardized string report.
    
    Args:
        summary_dict (dict): Dictionary produced by aggregate_seeded_runs.
        model_name (str): Name of the regression architecture.
        dataset_name (str): Evaluated benchmark dataset.
        
    Returns:
        str: Clean text representation for logs or terminal output.
    """
    r2_mean = summary_dict["r2_mean"]
    r2_std = summary_dict["r2_std"]
    rmse_mean = summary_dict["rmse_mean"]
    rmse_std = summary_dict["rmse_std"]
    mae_mean = summary_dict["mae_mean"]
    mae_std = summary_dict["mae_std"]
    
    report = (
        f"===============================================================\n"
        f"Evaluation Summary: {model_name} on {dataset_name}\n"
        f"---------------------------------------------------------------\n"
        f"R2 Score : {r2_mean:.4f} +/- {r2_std:.4f}\n"
        f"RMSE     : {rmse_mean:.4f} +/- {rmse_std:.4f}\n"
        f"MAE      : {mae_mean:.4f} +/- {mae_std:.4f}\n"
        f"==============================================================="
    )
    return report