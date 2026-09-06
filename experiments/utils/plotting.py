"""
Unified publication-ready plotting configuration for all experiments.
"""

import matplotlib.pyplot as plt
import seaborn as sns


def setup_publication_style(style="whitegrid", context="paper", dpi=300):
    """
    Apply uniform IEEE/ACM publication-ready plotting style across all experiments.
    
    Args:
        style (str): Seaborn theme. Default: "whitegrid"
        context (str): Seaborn context. Default: "paper"
        dpi (int): Figure resolution. Default: 300
    """
    sns.set_theme(style=style, context=context)
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 13,
        'axes.titlesize': 14,
        'legend.fontsize': 11,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'figure.dpi': dpi,
        'savefig.dpi': dpi,
        'figure.autolayout': True
    })
