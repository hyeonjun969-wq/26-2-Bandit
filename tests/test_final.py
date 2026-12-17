"""최종 산출물 점검: 정책 확률 형식, Pulse 범위."""
import pickle

import numpy as np
import pandas as pd

from src.etl import config as C


def test_final_policy_outputs_probabilities():
    from src.policy.final import FinalPolicy
    pol = FinalPolicy.load()
    ctx = pd.DataFrame({"sector": ["insurance", "car", "ad"], "pulse_group_v1": ["high", "mid", "low"],
                        "pulse_star": [80.0, 40.0, 10.0], "p_buy": [0.05, 0.02, 0.005], "p_bad": [0.02, 0.03, 0.05],
                        "r_accept": [0.5, 0.4, 0.3], "list_fee": [70000, 90000, 600]})
    out = pol.choose_reward(ctx, n_mc=200)
    P = out[["prob_A", "prob_B", "prob_C"]].to_numpy()
    assert np.allclose(P.sum(1), 1) and (P >= 0).all()
    assert (out[["exp_reward_A", "exp_reward_B", "exp_reward_C"]].to_numpy() >= 0).all()


def test_pulse_star_range():
    oot = pd.read_parquet(C.ROOT / "artifacts" / "pulse_oot.parquet")
    assert oot.pulse_star.between(0, 100).all()
