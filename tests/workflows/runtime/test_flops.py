"""Forward-FLOP proxy (#175)."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from src.models.flops import (
    FORWARD_FLOPS_KIND,
    count_torch_flops,
    forward_flops_proxy,
)


def test_linear_layer_flops_match_closed_form():
    layer = torch.nn.Linear(64, 32, bias=False)
    x = torch.randn(10, 64)
    # PyTorch counts a multiply-add as 2 FLOPs: 2 * batch * in * out.
    assert count_torch_flops(lambda: layer(x)) == 2 * 10 * 64 * 32


def test_no_torch_work_is_unknown_not_zero():
    assert count_torch_flops(lambda: sum(range(10))) is None


def test_failures_are_swallowed():
    def broken():
        raise RuntimeError("boom")

    assert count_torch_flops(broken) is None


def test_proxy():
    proxy = forward_flops_proxy(1000, 4)
    assert proxy is not None
    assert proxy["kind"] == FORWARD_FLOPS_KIND and proxy["value"] == 250.0
    assert "4 episodes" in proxy["method"]
    assert forward_flops_proxy(None, 4) is None
    assert forward_flops_proxy(10, 0) is None


class _LinearForecaster:
    """Maps the last 12 context values of each episode to a 6-step forecast."""

    def __init__(self):
        self.layer = torch.nn.Linear(12, 6)
        self.calls = 0

    def predict_batch(self, panel, episode_col):
        self.calls += 1
        out = {}
        for episode, rows in panel.groupby(episode_col, sort=False):
            x = torch.tensor(rows["bg_mM"].to_numpy()[-12:], dtype=torch.float32)
            out[episode] = self.layer(x[None, :]).detach().numpy()[0]
        return out


def test_eval_probe_reports_flops_per_episode():
    from experiments.nocturnal.eval import _probe_forward_flops

    panel = pd.DataFrame(
        {
            "episode_id": [f"p::ep{i}" for i in range(5) for _ in range(12)],
            "bg_mM": [5.0] * 60,
        }
    )
    model = _LinearForecaster()
    proxy = _probe_forward_flops(model, panel, "episode_id", {}, n_episodes=3)
    assert proxy is not None
    assert proxy["value"] == pytest.approx(2 * 12 * 6)  # one row per episode
    assert "3 episodes" in proxy["method"]
