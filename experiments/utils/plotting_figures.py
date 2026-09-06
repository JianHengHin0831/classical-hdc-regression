"""
Unified plotting utilities for publications (IEEE/ACM format).
Extracts common visualization patterns to eliminate code duplication.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def add_bar_labels(ax, format_str=".2f", offset=0.02, fontsize=10, fontweight="bold"):
    """
    Automatically add value labels on top of all bars in a bar chart.
    
    Args:
        ax: Matplotlib axis object
        format_str (str): Format string for labels (e.g., ".2f", ".3f"). Default: ".2f"
        offset (float): Vertical offset for labels above bars. Default: 0.02
        fontsize (int): Font size for labels. Default: 10
        fontweight (str): Font weight ("normal" or "bold"). Default: "bold"
    """
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(
                f"{h:{format_str}}",
                (p.get_x() + p.get_width() / 2., h + offset),
                ha='center', va='bottom', fontsize=fontsize, fontweight=fontweight
            )


def add_bar_labels_with_unit(ax, unit="", format_str=".2f", offset=0.02, fontsize=9, fontweight="bold"):
    """
    Add value labels with units on top of bars.
    
    Args:
        ax: Matplotlib axis object
        unit (str): Unit to append (e.g., "s", "%", "ms"). Default: ""
        format_str (str): Format string for labels. Default: ".2f"
        offset (float): Vertical offset. Default: 0.02
        fontsize (int): Font size. Default: 9
        fontweight (str): Font weight. Default: "bold"
    """
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            label = f"{h:{format_str}}{unit}" if unit else f"{h:{format_str}}"
            ax.annotate(
                label,
                (p.get_x() + p.get_width() / 2., h + offset),
                ha='center', va='bottom', fontsize=fontsize, fontweight=fontweight
            )


def save_figure(fig, output_dir, filename, dpi=300):
    """
    Save figure as PNG.
    
    Args:
        fig: Matplotlib figure object
        output_dir (str): Output directory path
        filename (str): Filename without extension (e.g., "fig1_comparison")
        dpi (int): Resolution in DPI. Default: 300
    """
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, f"{filename}.png")
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')


def plot_bar_comparison(
    df, x_col, y_col, hue_col,
    title, ylabel, xlabel=None,
    palette='Set2', figsize=(14, 5), dpi=300,
    ax=None, edgecolor='k', add_labels=True,
    label_format=".2f", label_offset=0.02,
    ylim=None, output_path=None
):
    """
    Create a publication-ready bar chart with automatic labels.
    
    Args:
        df (pd.DataFrame): Data frame
        x_col (str): Column name for x-axis
        y_col (str): Column name for y-axis (values)
        hue_col (str): Column name for hue/legend
        title (str): Figure title
        ylabel (str): Y-axis label
        xlabel (str, optional): X-axis label. Default: x_col
        palette (str): Seaborn color palette. Default: 'Set2'
        figsize (tuple): Figure size (width, height). Default: (14, 5)
        dpi (int): DPI for saving. Default: 300
        ax (Axes, optional): Existing matplotlib axis. If None, creates new figure
        edgecolor (str): Edge color for bars. Default: 'k'
        add_labels (bool): Whether to add value labels. Default: True
        label_format (str): Format for labels (e.g., ".2f", ".3f"). Default: ".2f"
        label_offset (float): Offset for label position. Default: 0.02
        ylim (tuple, optional): Y-axis limits (min, max). Default: None
        output_path (str, optional): Path to save figure (without extension)
    
    Returns:
        tuple: (figure, axis)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    sns.barplot(data=df, x=x_col, y=y_col, hue=hue_col, 
                palette=palette, edgecolor=edgecolor, ax=ax)
    
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel(ylabel, fontweight='bold')
    if xlabel:
        ax.set_xlabel(xlabel, fontweight='bold')
    
    if ylim:
        ax.set_ylim(ylim)
    
    if add_labels:
        add_bar_labels(ax, format_str=label_format, offset=label_offset)
    
    plt.tight_layout()
    
    if output_path:
        save_figure(fig, os.path.dirname(output_path), 
                   os.path.basename(output_path), dpi=dpi)
    
    return fig, ax


def plot_dual_bar_comparison(
    df, x_col, hue_col,
    y_cols, titles, ylabels,
    palette='Set2', figsize=(14, 5), dpi=300,
    edgecolor='k', add_labels=True,
    label_format=".2f", ylims=None,
    output_path=None, suptitle=None
):
    """
    Create two side-by-side bar charts for comparing two metrics.
    
    Args:
        df (pd.DataFrame): Data frame
        x_col (str): Column name for x-axis (categories)
        hue_col (str): Column name for legend/hue
        y_cols (list): List of two column names for y-axes
        titles (list): Titles for the two subplots
        ylabels (list): Y-axis labels for the two subplots
        palette (str): Seaborn color palette. Default: 'Set2'
        figsize (tuple): Figure size. Default: (14, 5)
        dpi (int): DPI. Default: 300
        edgecolor (str): Edge color for bars. Default: 'k'
        add_labels (bool): Add value labels. Default: True
        label_format (str): Label format. Default: ".2f"
        ylims (list, optional): List of two tuples for y-axis limits
        output_path (str, optional): Path to save (without extension)
        suptitle (str, optional): Overall figure title
    
    Returns:
        tuple: (figure, axes array)
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    for idx, (y_col, title, ylabel) in enumerate(zip(y_cols, titles, ylabels)):
        ax = axes[idx]
        sns.barplot(data=df, x=x_col, y=y_col, hue=hue_col,
                   palette=palette, edgecolor=edgecolor, ax=ax)
        
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        
        if ylims and ylims[idx]:
            ax.set_ylim(ylims[idx])
        
        if add_labels:
            add_bar_labels(ax, format_str=label_format)
    
    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if output_path:
        save_figure(fig, os.path.dirname(output_path),
                   os.path.basename(output_path), dpi=dpi)
    
    return fig, axes


def plot_line_comparison(
    df, x_col, y_col, hue_col,
    title, ylabel, xlabel=None,
    palette='deep', marker='o', figsize=(10, 5.5), dpi=300,
    grid=True, x_scale='linear', ax=None,
    linewidth=2.5, markersize=8, output_path=None
):
    """
    Create a publication-ready line chart.
    
    Args:
        df (pd.DataFrame): Data frame
        x_col (str): Column name for x-axis
        y_col (str): Column name for y-axis
        hue_col (str): Column name for legend/hue
        title (str): Figure title
        ylabel (str): Y-axis label
        xlabel (str, optional): X-axis label
        palette (str): Color palette. Default: 'deep'
        marker (str): Marker style. Default: 'o'
        figsize (tuple): Figure size. Default: (10, 5.5)
        dpi (int): DPI. Default: 300
        grid (bool): Whether to show grid. Default: True
        x_scale (str): X-axis scale ('linear' or 'log'). Default: 'linear'
        ax (Axes, optional): Existing axis
        linewidth (float): Line width. Default: 2.5
        markersize (int): Marker size. Default: 8
        output_path (str, optional): Path to save
    
    Returns:
        tuple: (figure, axis)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    sns.lineplot(data=df, x=x_col, y=y_col, hue=hue_col,
                palette=palette, marker=marker, linewidth=linewidth,
                markersize=markersize, ax=ax)
    
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel(ylabel, fontweight='bold')
    if xlabel:
        ax.set_xlabel(xlabel, fontweight='bold')
    
    if x_scale == 'log':
        ax.set_xscale('log')
    
    if grid:
        ax.grid(True, which='both', ls='-', alpha=0.2)
    
    plt.tight_layout()
    
    if output_path:
        save_figure(fig, os.path.dirname(output_path),
                   os.path.basename(output_path), dpi=dpi)
    
    return fig, ax


def plot_box_comparison(
    df, x_col, y_col, hue_col,
    title, ylabel, xlabel=None,
    palette='pastel', figsize=(9, 5), dpi=300,
    ax=None, output_path=None
):
    """
    Create a publication-ready box plot.
    
    Args:
        df (pd.DataFrame): Data frame
        x_col (str): Column name for x-axis
        y_col (str): Column name for y-axis
        hue_col (str): Column name for legend/hue
        title (str): Figure title
        ylabel (str): Y-axis label
        xlabel (str, optional): X-axis label
        palette (str): Color palette. Default: 'pastel'
        figsize (tuple): Figure size. Default: (9, 5)
        dpi (int): DPI. Default: 300
        ax (Axes, optional): Existing axis
        output_path (str, optional): Path to save
    
    Returns:
        tuple: (figure, axis)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    sns.boxplot(data=df, x=x_col, y=y_col, hue=hue_col,
               palette=palette, ax=ax)
    
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel(ylabel, fontweight='bold')
    if xlabel:
        ax.set_xlabel(xlabel, fontweight='bold')
    
    plt.tight_layout()
    
    if output_path:
        save_figure(fig, os.path.dirname(output_path),
                   os.path.basename(output_path), dpi=dpi)
    
    return fig, ax


def plot_wilcoxon_residual_distribution(
    errors_a,
    errors_b,
    labels,
    title,
    ylabel,
    test_result,
    test_description,
    palette=None,
    figsize=(8, 5),
    output_path=None,
    dpi=300,
):
    """Plot pooled residual distributions with Wilcoxon significance annotation."""
    if palette is None:
        palette = ["#95A5A6", "#E67E22"]
    fig, ax = plt.subplots(figsize=figsize)
    plot_data = [errors_a, errors_b]

    sns.boxplot(data=plot_data, ax=ax, width=0.4, palette=palette, boxprops=dict(alpha=0.7))
    sns.stripplot(data=plot_data, ax=ax, size=2, jitter=0.2, color="black", alpha=0.15)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")

    p_val = float(test_result["p_value"])
    w_stat = float(test_result["statistic"])
    sig_status = "(Statistically Significant: p < 0.05)" if p_val < 0.05 else "(Not Significant)"
    sig_text = f"{test_description}\nW = {w_stat:.1f}, p = {p_val:.4e} {sig_status}"

    y_max = max(np.percentile(plot_data[0], 99), np.percentile(plot_data[1], 99))
    ax.plot([0, 0, 1, 1], [y_max * 1.05, y_max * 1.08, y_max * 1.08, y_max * 1.05], lw=1.5, c="k")
    ax.text(0.5, y_max * 1.10, sig_text, ha="center", va="bottom",
            color="#C0392B" if p_val < 0.05 else "#2C3E50", fontweight="bold")
    ax.set_ylim(top=y_max * 1.30)
    ax.set_title(title, fontweight="bold")

    plt.tight_layout()

    if output_path:
        save_figure(
            fig,
            os.path.dirname(output_path),
            os.path.basename(output_path),
            dpi=dpi,
        )

    return fig, ax


def plot_parity_panels(
    panels,
    suptitle,
    output_path=None,
    figsize_per_panel=(5.5, 5),
    sharey=True,
    point_alpha=0.6,
    point_size=35,
    edgecolor="k",
    dpi=300,
):
    """Plot one or more parity panels (true vs predicted) with an ideal-fit reference line."""
    n_panels = len(panels)
    if n_panels == 0:
        return None, None

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(figsize_per_panel[0] * n_panels, figsize_per_panel[1]),
        sharey=sharey,
    )
    if n_panels == 1:
        axes = [axes]

    for idx, (ax, panel) in enumerate(zip(axes, panels)):
        y_true = np.asarray(panel["y_true"])
        y_pred = np.asarray(panel["y_pred"])

        ax.scatter(
            y_true,
            y_pred,
            alpha=point_alpha,
            edgecolors=edgecolor,
            s=point_size,
            c=panel.get("color", None),
        )

        min_v = min(np.min(y_true), np.min(y_pred))
        max_v = max(np.max(y_true), np.max(y_pred))
        ax.plot([min_v, max_v], [min_v, max_v], "r--", lw=2, label="Ideal Fit (y = x)")

        ax.set_title(panel.get("title", ""), fontweight="bold")
        ax.set_xlabel(panel.get("x_label", "True Property Value"), fontweight="bold")
        if idx == 0:
            ax.set_ylabel(panel.get("y_label", "Predicted Property Value"), fontweight="bold")
        ax.legend(loc=panel.get("legend_loc", "upper left"))

    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_path:
        save_figure(
            fig,
            os.path.dirname(output_path),
            os.path.basename(output_path),
            dpi=dpi,
        )

    return fig, axes
