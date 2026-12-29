from pathlib import Path

import numpy as np

from ddpg_bidding.config import load_config
from ddpg_bidding.data import load_prices

ROOT = Path(__file__).resolve().parents[1]


def short_run(seed):
    from ddpg_bidding.train import train

    cfg = load_config(ROOT / "configs" / "episode5.json")
    cfg.train.n_episodes = 20
    cfg.agent.batch_size = 16
    data = load_prices(ROOT / cfg.data.path)
    _, history, evaluations = train(cfg, seed, data=data, eval_every=10, log=lambda *_: None)
    return history, evaluations


def test_training_runs_and_is_reproducible():
    h1, e1 = short_run(seed=3)
    h2, e2 = short_run(seed=3)
    assert len(h1) == 20 and len(e1) == 2
    r1 = np.array([h["reward"] for h in h1])
    assert np.all(np.isfinite(r1))
    assert np.array_equal(r1, np.array([h["reward"] for h in h2]))
    assert np.array_equal([h["critic_loss"] for h in h1[5:]], [h["critic_loss"] for h in h2[5:]])
    assert e1 == e2


def test_training_keeps_the_best_policy_on_the_train_days(monkeypatch):
    from ddpg_bidding import train as module

    cfg = load_config(ROOT / "configs" / "episode5.json")
    cfg.train.n_episodes = 20
    cfg.agent.batch_size = 16
    train_scores = iter([0.1, 0.3, 0.2, 0.0])   # best at the second evaluation
    test_scores = iter([0.0, 0.1, 0.2, 0.3])    # best at the last one, which must not matter
    offers = []

    def scripted(policy, env, targets):
        if len(targets) > 1000:
            return {"normalized_reward": next(train_scores)}
        offers.append(np.concatenate(policy(env.observe(10))))
        return {"normalized_reward": next(test_scores)}

    monkeypatch.setattr(module, "evaluate_policy", scripted)
    setup, _, _ = module.train(cfg, seed=3, data=load_prices(ROOT / cfg.data.path), eval_every=5,
                               log=lambda *_: None)
    kept = np.concatenate(setup.greedy_policy(cfg)(setup.env.observe(10)))
    assert np.array_equal(kept, offers[1])
    assert not np.array_equal(kept, offers[3])
