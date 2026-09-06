"""
Serialization utilities for handling NumPy objects in JSON.
"""

import json
import numpy as np


class NpEncoder(json.JSONEncoder):
    """
    Custom JSON encoder that handles NumPy types and arrays.
    
    Converts:
    - np.integer, np.floating → Python int, float
    - np.ndarray → Python list
    - np.bool_ → Python bool
    """
    
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return super().default(obj)
