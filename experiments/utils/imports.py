"""
Unified import configuration for all experiments.
"""

import os
import sys


def ensure_project_imports():
    """
    Ensure that the project root is in sys.path for importing src.* modules.
    Call this at the start of any experiment script.
    """
    current_script = os.path.abspath(__file__)
    experiments_dir = os.path.dirname(os.path.dirname(current_script))  # Go up 2 levels: utils -> experiments -> root
    project_root = os.path.dirname(experiments_dir)
    
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    return project_root
