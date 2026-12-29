"""The persistence value of the README table, which depends on the data, the split, the target hour and the profit."""

from pathlib import Path

import pytest

from ddpg_bidding.config import load_config
from ddpg_bidding.data import load_prices
from ddpg_bidding.evaluate import evaluate_policy, persistence_policy
from ddpg_bidding.train import build

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["episode5", "episode7", "episode10"])
def test_persistence_baseline_matches_readme(name):
    cfg = load_config(ROOT / "configs" / f"{name}.json")
    setup = build(cfg, seed=0, data=load_prices(ROOT / cfg.data.path))
    policy = persistence_policy(cfg.market.costs, cfg.market.capacities, cfg.data.target_hour)
    result = evaluate_policy(policy, setup.env, setup.split.test_targets)
    assert result["n_days"] == 224
    assert result["normalized_reward"] == pytest.approx(0.3033014084980861, abs=1e-12)
