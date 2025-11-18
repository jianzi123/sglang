# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""NVTX utilities for performance profiling."""

import os
from contextlib import contextmanager
from typing import Optional

# Check if NVTX profiling should be enabled
_ENABLE_NVTX = bool(int(os.environ.get("SGLANG_ENABLE_NVTX", "0")))

if _ENABLE_NVTX:
    try:
        import torch.cuda.nvtx as nvtx
        _NVTX_AVAILABLE = True
    except ImportError:
        _NVTX_AVAILABLE = False
        import warnings
        warnings.warn("NVTX requested but torch.cuda.nvtx not available")
else:
    _NVTX_AVAILABLE = False


@contextmanager
def nvtx_range(name: str, color: Optional[str] = None):
    """Context manager for NVTX range profiling.

    Args:
        name: Name of the range
        color: Optional color for the range (e.g., "green", "red", "blue")

    Example:
        with nvtx_range("forward_pass", color="green"):
            model.forward(x)
    """
    if _NVTX_AVAILABLE:
        nvtx.range_push(name)
    try:
        yield
    finally:
        if _NVTX_AVAILABLE:
            nvtx.range_pop()


def nvtx_range_push(name: str):
    """Push an NVTX range marker.

    Args:
        name: Name of the range
    """
    if _NVTX_AVAILABLE:
        nvtx.range_push(name)


def nvtx_range_pop():
    """Pop the current NVTX range marker."""
    if _NVTX_AVAILABLE:
        nvtx.range_pop()


# Category-specific context managers
@contextmanager
def nvtx_attention_range(name: str):
    """NVTX range for attention operations."""
    with nvtx_range(f"attention/{name}", color="green"):
        yield


@contextmanager
def nvtx_moe_range(name: str):
    """NVTX range for MoE operations."""
    with nvtx_range(f"moe/{name}", color="red"):
        yield


@contextmanager
def nvtx_gemm_range(name: str):
    """NVTX range for GEMM operations."""
    with nvtx_range(f"gemm/{name}", color="blue"):
        yield


@contextmanager
def nvtx_forward_range(name: str):
    """NVTX range for forward pass operations."""
    with nvtx_range(f"forward/{name}", color="yellow"):
        yield


@contextmanager
def nvtx_sampler_range(name: str):
    """NVTX range for sampling operations."""
    with nvtx_range(f"sampler/{name}", color="magenta"):
        yield
