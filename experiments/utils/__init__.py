"""
Unified utilities module for all experiments.
Extracts common functionality: plotting, serialization, data preprocessing, config loading.
"""

from .plotting import setup_publication_style
from .plotting_figures import (
    add_bar_labels,
    add_bar_labels_with_unit,
    save_figure,
    plot_bar_comparison,
    plot_dual_bar_comparison,
    plot_line_comparison,
    plot_box_comparison,
    plot_wilcoxon_residual_distribution,
    plot_parity_panels,
)
from .serialization import NpEncoder
from .imports import ensure_project_imports
from .preprocessing import prepare_and_split_data
from .config_loader import load_config, load_phase_config, find_config_file, get_model_hyperparams

__all__ = [
    "setup_publication_style",
    "add_bar_labels",
    "add_bar_labels_with_unit",
    "save_figure",
    "plot_bar_comparison",
    "plot_dual_bar_comparison",
    "plot_line_comparison",
    "plot_box_comparison",
    "plot_wilcoxon_residual_distribution",
    "plot_parity_panels",
    "NpEncoder",
    "ensure_project_imports",
    "prepare_and_split_data",
    "load_config",
    "load_phase_config",
    "find_config_file",
    "get_model_hyperparams",
]
