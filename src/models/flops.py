# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Forward-pass FLOPs as a hardware-independent compute proxy (#175).

:func:`count_torch_flops` runs a callable under PyTorch's
``torch.utils.flop_counter.FlopCounterMode`` and returns the floating-point
operations of the matrix multiplications, convolutions and attention it
executed (PyTorch counts a multiply-add as 2 FLOPs). Wall-clock time depends on
the machine and its load; FLOPs don't.

Limits (recorded in each proxy's ``method``):

- Only torch operators with registered FLOP formulas are counted; element-wise
  work, custom CUDA kernels and anything outside torch (tree ensembles,
  statsmodels) contribute nothing. A model that ran no counted operator gets
  ``None``, not 0, because its compute is unknown, not zero.
- Inference only. Training FLOPs are not measured.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)

FORWARD_FLOPS_KIND = "forward_flops_per_episode"


def count_torch_flops(fn: Callable[[], Any]) -> Optional[int]:
    """FLOPs of the torch operators *fn* runs, or ``None`` if none were counted.

    *fn*'s result is discarded. Returns ``None`` (and logs) when torch or the
    counter is unavailable or *fn* fails, so a probe never breaks a run.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        log.warning("torch FlopCounterMode unavailable; FLOPs not measured")
        return None
    try:
        with FlopCounterMode(display=False) as counter:
            fn()
    except Exception as exc:  # noqa: BLE001 - accounting must not fail a run
        log.warning("FLOP probe failed: %s", exc)
        return None
    total = int(counter.get_total_flops())
    return total or None


def forward_flops_proxy(total_flops: Optional[int], n_episodes: int) -> Optional[dict]:
    """A manifest ``compute_proxy`` for *total_flops* over *n_episodes*."""
    if total_flops is None or n_episodes <= 0:
        return None
    return {
        "kind": FORWARD_FLOPS_KIND,
        "value": total_flops / n_episodes,
        "method": (
            f"torch FlopCounterMode over predict_batch of {n_episodes} episodes; "
            "counted torch operators only"
        ),
    }
