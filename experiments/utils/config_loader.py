"""
Unified configuration loading utilities for Phase 1 and Phase 2 experiments.
"""

import os
import yaml
from typing import Dict, Any, Optional, Tuple


def load_config(yaml_path: str) -> Dict[str, Any]:
    """
    Load a general YAML configuration file.
    
    Args:
        yaml_path (str): Path to the YAML configuration file
    
    Returns:
        dict: Parsed YAML configuration
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_phase_config(yaml_path: str, phase: str = "phase1") -> Dict[str, Any]:
    """
    Load Phase 1 or Phase 2 specific configuration.
    
    Handles nested config structure where phase-specific settings are under
    'phase1' or 'phase2' keys, with fallback to top-level 'experiment' settings.
    
    Args:
        yaml_path (str): Path to the YAML configuration file
        phase (str): Phase to extract ("phase1" or "phase2"). Default: "phase1"
    
    Returns:
        dict: Phase-specific configuration with experiment settings merged
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)
    
    if phase in full_cfg:
        cfg = full_cfg[phase]
        cfg["experiment"] = full_cfg.get("experiment", {})
        return cfg
    
    return full_cfg


def find_config_file(
    custom_path: Optional[str] = None,
    phase: str = "phase1",
    script_dir: Optional[str] = None
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Locate and load a configuration file with automatic fallback.
    
    Search priority:
    1. Custom path (if provided)
    2. Phase-specific best parameters: configs/best_phase{N}_params.yaml
    3. General grid search config: configs/grid_search.yaml
    
    Args:
        custom_path (str, optional): Explicit path to config file
        phase (str): Which phase ("phase1" or "phase2") for default search. Default: "phase1"
        script_dir (str, optional): Directory of calling script. If None, uses current file's dir.
    
    Returns:
        tuple: (config_dict, config_path) or (None, None) if not found
    """
    if script_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Go up from utils to experiments directory
        script_dir = os.path.dirname(script_dir)
    
    candidate_paths = []
    
    if custom_path:
        candidate_paths.append(custom_path)
    
    phase_num = phase.replace("phase", "").strip()
    candidate_paths.extend([
        os.path.join(script_dir, f"../configs/best_phase{phase_num}_params.yaml"),
        os.path.join(script_dir, "../configs/grid_search.yaml")
    ])
    
    for path in candidate_paths:
        if path and os.path.exists(path):
            try:
                cfg = load_phase_config(path, phase=phase)
                if cfg:
                    return cfg, path
            except Exception:
                continue
    
    return None, None


def get_model_hyperparams(config: Dict[str, Any], dataset_name: str, model_key: str) -> Dict[str, Any]:
    """
    Extract hyperparameters for a specific model on a specific dataset.
    
    Handles common naming aliases (e.g., "core_algebraic", "core-algebraic", "Core Algebraic").
    
    Args:
        config (dict): Configuration dictionary (typically from load_phase_config)
        dataset_name (str): Dataset name (e.g., "esol", "freesolv", "lipophilicity")
        model_key (str): Model identifier. Can be:
            - "core_algebraic" (aliases: "core-algebraic")
            - "iterative" (aliases: "iterative_feedback", "iterative-feedback", "iterative_based")
            - "solver" (aliases: "closed_form_solver", "closed-form-solver", "solver_based")
    
    Returns:
        dict: Hyperparameters for the model on the dataset, or {} if not found
    """
    if not config:
        return {}
    
    d_name = dataset_name.lower().strip()
    dataset_cfg = config.get(d_name, {})
    
    # Define aliases for each model type
    alias_map = {
        "core_algebraic": ["core_algebraic", "core-algebraic"],
        "iterative": ["iterative_feedback", "iterative", "iterative-feedback", "iterative_based"],
        "solver": ["closed_form_solver", "solver", "closed-form-solver", "solver_based"]
    }
    
    # Try each alias
    for alias in alias_map.get(model_key, [model_key]):
        if alias in dataset_cfg:
            return dataset_cfg[alias]
    
    return {}
