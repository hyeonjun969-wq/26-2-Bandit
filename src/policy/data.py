"""Track 2 데이터: 제안 = (맥락, 배정 정책 A/B/C, 배정 확률 1/3, 결과).

맥락은 제안 시점에 알 수 있는 정보만: 섹터·조건·정가·판매자 단가, v1 그룹(금액 규칙이 v1 그룹 기준이므로),
월별 out-of-time P★ (그 달 이전 데이터로만 학습한 Pulse), 고객 행동 요약. 성별·연령·MBTI는 쓰지 않는다(Q5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..etl import config as C

POLICY_START = pd.Timestamp("2026-02-01")   # P★ out-of-time 점수가 있는 첫 달
RATE = {("high", "A"): .10, ("high", "B"): .07, ("high", "C"): .05,
        ("mid", "A"): .03, ("mid", "B"): .00, ("mid", "C"): -.02,
        ("low", "A"): -.05, ("low", "B"): -.07, ("low", "C"): -.10}
ARMS = ["A", "B", "C"]


def expected_reward(list_fee, group, arm):
    """운영 규칙상 기대 보상액 = 정가 × (10% + 그룹·정책 평균 비율). 0원 미만은 0."""
    r = np.array([RATE[(g, arm)] for g in group])
    return np.maximum(0, list_fee * (0.10 + r))


def next_active_days(T, offers: pd.DataFrame, days=14) -> pd.Series:
    """제안 후 days일 동안 앱에 접속한 날 수 (결과 변수, 리텐션 지표)."""
    ss = T["sessions"][["customer_id", "event_time"]].copy()
    ss["day"] = ss.event_time.dt.normalize()
    ss = ss.drop_duplicates(["customer_id", "day"])
    by = {c: g.day.values for c, g in ss.groupby("customer_id")}
    out = np.zeros(len(offers))
    for i, (c, t) in enumerate(zip(offers.customer_id.values, offers.offer_time.values)):
        dd = by.get(c)
        if dd is None:
            continue
        t0 = np.datetime64(pd.Timestamp(t).normalize())
        out[i] = np.sum((dd > t0) & (dd <= t0 + np.timedelta64(days, "D")))
    return pd.Series(out, index=offers.index)


def build(T, F, L, oot) -> pd.DataFrame:
    d = F.merge(L, on="offer_id").merge(oot[["offer_id", "pulse_star", "p_buy", "p_bad"]], on="offer_id")
    d = d[d.offer_time >= POLICY_START].copy()
    ref = T["offers"].set_index("offer_id")
    d["base_reward"] = ref.base_reward.reindex(d.offer_id).to_numpy()
    d["list_fee"] = d.base_reward * 10
    d["unit_price"] = d.list_fee * d.fee_multiplier
    for a in ARMS:
        d[f"exp_reward_{a}"] = expected_reward(d.list_fee.to_numpy(), d.pulse_group_v1.to_numpy(), a)
    d["active14"] = next_active_days(T, d)
    d["active14_mature"] = (d.offer_time + pd.Timedelta(days=15) <= C.DATA_END).astype(int)
    d["high_pulse"] = (d.pulse_star >= 66).astype(int)
    d["db_engage"] = d.y_faithful * d.high_pulse          # 가치 있는 고객의 성실한 참여
    d["split"] = np.where(d.offer_time <= C.TRAIN_END, "train", "eval")
    return d.reset_index(drop=True)
