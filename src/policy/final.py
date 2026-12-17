"""최종 정책 (제출 형태): 제안 시점에 알 수 있는 정보 → A·B·C 선택 확률과 기대 리워드.

정책 = Thompson Sampling (정책별 베이지안 선형 모델, 맥락 = 섹터 × v1 그룹 + Pulse(P★)·구매확률·불성실확률·수락률)
- 확률은 사후분포 표본 중 각 정책이 최고일 비율 (몬테카를로)
- 운영 중에는 update()로 관측된 마진을 계속 반영 (온라인 학습)
- 성별·연령·MBTI는 쓰지 않음

사용 예
    pol = FinalPolicy.load()
    probs = pol.choose_reward(offer_context_df)   # columns: prob_A, prob_B, prob_C, exp_reward_A.. , recommended
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from ..etl import config as C
from .data import ARMS, expected_reward

REQUIRED = ["sector", "pulse_group_v1", "pulse_star", "p_buy", "p_bad", "r_accept", "list_fee"]


class FinalPolicy:
    def __init__(self, ts):
        self.ts = ts

    @classmethod
    def load(cls, path=None):
        path = path or C.ROOT / "artifacts" / "cp4" / "policies.pkl"
        return cls(pickle.load(open(path, "rb"))["ts_pulse"])

    def choose_reward(self, ctx: pd.DataFrame, n_mc: int = 300, seed: int = 0) -> pd.DataFrame:
        miss = [c for c in REQUIRED if c not in ctx]
        if miss:
            raise ValueError(f"필요한 맥락이 없습니다: {miss}")
        self.ts.n_mc = n_mc
        P = self.ts.probs(ctx, np.random.default_rng(seed))
        out = pd.DataFrame(P, columns=[f"prob_{a}" for a in ARMS], index=ctx.index)
        for a in ARMS:
            out[f"exp_reward_{a}"] = expected_reward(ctx.list_fee.to_numpy(), ctx.pulse_group_v1.to_numpy(), a)
        out["recommended"] = np.array(ARMS)[P.argmax(1)]
        return out

    def update(self, ctx: pd.DataFrame, arm: np.ndarray, margin: np.ndarray, unit_price: np.ndarray):
        self.ts.update(self.ts.phi(ctx), np.asarray(arm), np.asarray(margin) / np.asarray(unit_price))
