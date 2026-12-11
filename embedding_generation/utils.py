"""Utility functions for data conversion and processing."""

import numbers
import collections.abc
import numpy as np
import torch


def to_python(x):
    """
    Convert tensors/np scalars to plain Python types for clean formatting.

    Args:
        x: Input data (tensor, array, or scalar)

    Returns:
        Python native type
    """
    if torch.is_tensor(x):
        return x.item() if x.numel() == 1 else x.detach().cpu().tolist()
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return x.item()
    return x
