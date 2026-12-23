"""웹데모 어댑터: 데모가 쓰는 알고리즘을 한곳에 모은 교체 지점.

새 Pulse·정책·적합도 알고리즘으로 바꿀 때는 아래 클래스와 같은 메서드를 가진 클래스를 만들고
`src/demo/config.py`의 PULSE / POLICY / FIT 설정만 바꾼 뒤 `python -m src.demo.build`를 다시 실행한다.
웹페이지(demo/)는 build가 만든 demo/data/demo_data.js 규격만 읽으므로 고칠 필요가 없다.

필수 인터페이스
    PulseAdapter
        name: str
        snapshot(customer_ids, times) -> DataFrame       # 그 시각 직전까지 수집된 정보만 사용한 고객 피처
        score(snap) -> DataFrame[pulse, p_buy, p_bad]    # pulse 0~100
        drivers(snap, k) -> list[list[(label, value)]]   # 점수를 올리고/내린 요인 (+는 상승 요인)
        whatif(snap_stream_rows) ...                      # build.py가 가상 이벤트를 스트림에 더해 다시 snapshot
    PolicyAdapter
        name: str
        choose(ctx) -> DataFrame[prob_A.., exp_reward_A.., recommended]
"""
from __future__ import annotations

import pickle
import re

import numpy as np
import pandas as pd

from ..etl import config as C
from ..pulse import snapshot as SN
from ..policy.final import FinalPolicy


# ---------------------------------------------------------------- 피처 이름 → 판매자가 읽는 말
_FEATURE_GROUPS = [
    (r"misc|misconduct|flagged|suspended", "불성실·검토 이력"),
    (r"noshow|sameday_cancel|n_cancel", "노쇼·취소"),
    (r"purchase", "구매 이력"),
    (r"srev", "판매자 평가"),
    (r"complete", "상담·시청 완료"),
    (r"accept|decline", "제안 수락·거절"),
    (r"expire", "제안 무응답"),
    (r"resp", "응답 속도"),
    (r"scr_rewards", "리워드 화면 조회"),
    (r"scr_insurance|need_insurance|ins_budget|insurance_policies", "보험 관심·니즈"),
    (r"scr_car|need_car|car_budget|car_age|car_owned", "자동차 관심·니즈"),
    (r"scr_ads|ad_abandon", "광고 이용"),
    (r"session|dur_sum|active_day|days_since_session", "앱 활동"),
    (r"n_offer", "받은 제안 수"),
    (r"pulse_v1", "이전 이용 이력(v1)"),
    (r"tenure|backfill", "가입 기간"),
    (r"cat_|cs_children|cs_married", "가입 정보"),
]


def feature_label(name: str) -> str:
    for pat, lab in _FEATURE_GROUPS:
        if re.search(pat, name):
            return lab
    return "기타"


class PStarPulse:
    """최종 Pulse P★ (방향 고정 GBM). artifacts/pulse_star.pkl"""

    def __init__(self, T, out, S, path=None):
        self.T, self.out, self.S = T, out, S
        self.model = pickle.load(open(path or C.ROOT / "artifacts" / "pulse_star.pkl", "rb"))
        self.name = f"P★ 방향 고정 GBM (κ={self.model.kappa:g})"

    def snapshot(self, customer_ids, times, S=None):
        return SN.customer_snapshot(self.T, self.out, self.S if S is None else S,
                                    pd.Series(list(customer_ids)), pd.Series(list(times)))

    def score(self, snap):
        pb, pdd = self.model.components(snap)
        raw = self.model.score(snap)
        return pd.DataFrame({"pulse": np.round(self.model.to_pulse(raw), 1), "p_buy": pb, "p_bad": pdd},
                            index=snap.index)

    def drivers(self, snap, k=3):
        """원점수 = log P(구매) + κ log(1−P(불성실)). 두 모델의 SHAP(logit)을 원점수 기여로 환산해 요인군별 합산."""
        m = self.model
        X = m._X(snap)
        pb, pdd = m.components(snap)
        cb = m.m_buy_.booster_.predict(X, pred_contrib=True)[:, :-1] * (1 - pb)[:, None]
        cd = m.m_bad_.booster_.predict(X, pred_contrib=True)[:, :-1] * (-m.kappa * pdd)[:, None]
        tot = cb + cd
        labels = np.array([feature_label(c) for c in X.columns])
        uniq = sorted(set(labels))
        G = np.stack([tot[:, labels == u].sum(1) for u in uniq], axis=1)
        res = []
        for row in G:
            pos = [(uniq[i], round(float(row[i]), 3)) for i in np.argsort(-row)[:k] if row[i] > 0.02]
            neg = [(uniq[i], round(float(row[i]), 3)) for i in np.argsort(row)[:k] if row[i] < -0.02]
            res.append(pos + neg)
        return res


class ThompsonPolicy:
    """최종 리워드 정책: Pulse 맥락 Thompson Sampling (src/policy/final.py)."""
    name = "Pulse 맥락 Thompson Sampling"

    def __init__(self):
        self.pol = FinalPolicy.load()

    def choose(self, ctx: pd.DataFrame) -> pd.DataFrame:
        return self.pol.choose_reward(ctx.reset_index(drop=True), n_mc=400, seed=0)
