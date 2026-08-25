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


def compute_mann_whitney_u(errors_model_a, errors_model_b, alternative='two-sided'):
    """
    Performs non-parametric Mann-Whitney U testing to evaluate whether the prediction 
    error distributions between two regression paradigms (e.g., Solver-based vs. 
    Iterative Feedback) differ with statistical significance.
    
    Args:
        errors_model_a (array-like): Residual errors or evaluation metric list from Model A.
        errors_model_b (array-like): Residual errors or evaluation metric list from Model B.
        alternative (str): Defines the alternative hypothesis ('two-sided', 'less', 'greater').
                           Default is 'two-sided'. Use 'less' if testing if Model A error < Model B error.
                           
    Returns:
        dict: Statistical test results including U statistic, p-value, and hypothesis outcome.
    """
    errors_a = np.asarray(errors_model_a)
    errors_b = np.asarray(errors_model_b)
    
    u_stat, p_value = stats.mannwhitneyu(errors_a, errors_b, alternative=alternative)
    is_significant = p_value < 0.05
    
    return {
        "u_statistic": float(u_stat),
        "p_value": float(p_value),
        "significant_at_0_05": bool(is_significant),
        "hypothesis_rejected": bool(is_significant)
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