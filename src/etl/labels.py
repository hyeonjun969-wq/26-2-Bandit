"""제안 단위 결과와 라벨 성숙도.

`outcome_table`은 제안마다 각 결과가 *서버에 수집된 시각*(ingest_time)을 담는다.
`labels_as_of(out, as_of)`는 시각 as_of에 알 수 있었던 라벨과 "확정 여부(matured)"를 돌려준다.
학습 라벨은 반드시 학습 컷오프 시각을 as_of로 넣어 만든다 → 미래 정보 누수 차단.

라벨 정의
- y_accept   : 제안 수락 (광고는 시청 시작을 수락으로 간주)
- y_complete : 유효 완료 (reward_paid 존재)
- y_bad      : 노쇼 · 당일 취소 · 불성실 판정 중 하나
- y_faithful : 완료했고 불성실 판정이 없음
- y_purchase : 귀속 창 안의 구매 보고 (완료 없이 구매한 사례는 데이터에 없음)
확정 규칙
- 결과(완료·노쇼·취소): 제안 후 OUTCOME_MATURE_DAYS 경과 또는 결과 수신
- 불성실: 제안 후 MISCONDUCT_MATURE_DAYS 경과 또는 판정 수신
- 구매: 구매 보고 수신, 또는 미완료가 확정, 또는 완료 시각 + 귀속 창 + 보고 지연 여유 경과
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _first(df: pd.DataFrame, name: str, extra: list[str] | None = None, mask=None) -> pd.DataFrame:
    d = df if mask is None else df[mask]
    cols = ["offer_id", "ingest_time", "event_time"] + (extra or [])
    d = d[cols].sort_values("ingest_time").drop_duplicates("offer_id", keep="first")
    ren = {"ingest_time": f"t_{name}", "event_time": f"et_{name}"}
    ren.update({e: f"{name}_{e}" for e in (extra or [])})
    return d.rename(columns=ren).set_index("offer_id")


def outcome_table(T: dict[str, pd.DataFrame]) -> pd.DataFrame:
    of = T["offers"].set_index("offer_id")
    oe = T["offer_events"]
    out = of[["customer_id", "seller_id", "sector", "condition", "offer_time", "offer_ingest",
              "expires_in_hours", "reward_won", "arm", "propensity", "pulse_v1", "pulse_group_v1"]].copy()
    for et, name in [("offer_accepted", "accept"), ("offer_declined", "decline"), ("offer_expired", "expire"),
                     ("ad_play_started", "adstart"), ("meeting_no_show", "noshow"),
                     ("meeting_checked_in", "checkin"), ("ad_play_abandoned", "adabandon")]:
        out = out.join(_first(oe, name, mask=oe.event_type == et))
    out = out.join(_first(T["paid"], "paid", ["amount"]))
    out = out.join(_first(T["charged"], "charged", ["amount"]))
    out = out.join(_first(T["refunded"], "refunded", ["amount"]))
    out = out.join(_first(T["misconduct"], "misc", ["code"]))
    out = out.join(_first(T["purchases"], "purch", ["amount", "purchase_date"]))
    out = out.join(_first(T["cancellations"], "cancel", ["same_day"]))
    out = out.join(_first(T["seller_reviews"], "srev", ["stars", "rel_stars"]))
    out = out.join(_first(T["customer_reviews"], "crev", ["stars"]))
    # 응답 시각: 상담은 수락/거절, 광고는 시청 시작/거절 (event_time 기준 경과 분)
    resp_et = out[["et_accept", "et_decline", "et_adstart"]].min(axis=1)
    resp_t = out[["t_accept", "t_decline", "t_adstart"]].min(axis=1)
    out["t_response"] = resp_t
    out["response_minutes"] = (resp_et - out.offer_time).dt.total_seconds() / 60
    return out.reset_index()


def labels_as_of(out: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """as_of 시각에 알 수 있었던 라벨. 확정되지 않은 라벨은 *_mature=0."""
    a = pd.Timestamp(as_of)
    known = lambda col: out[col].notna() & (out[col] <= a)  # noqa: E731
    age_days = (a - out.offer_time).dt.total_seconds() / 86400
    L = pd.DataFrame({"offer_id": out.offer_id})

    is_ad = out.sector.eq("ad")
    accept = np.where(is_ad, known("t_adstart"), known("t_accept"))
    responded = known("t_response")
    expired = known("t_expire")
    L["y_accept"] = accept.astype(int)
    L["accept_mature"] = (responded | expired | (age_days > out.expires_in_hours / 24 + 1)).astype(int)
    rm = out.response_minutes.where(responded)
    L["response_minutes"] = rm

    out_mature_days = out.sector.map(C.OUTCOME_MATURE_DAYS)
    completed = known("t_paid")
    L["y_complete"] = completed.astype(int)
    L["complete_mature"] = (completed | (age_days > out_mature_days)).astype(int)

    noshow = known("t_noshow")
    sameday = known("t_cancel") & out.cancel_same_day.fillna(False).astype(bool)
    misc = known("t_misc")
    L["y_noshow"] = noshow.astype(int)
    L["y_sameday_cancel"] = sameday.astype(int)
    L["y_cancel"] = known("t_cancel").astype(int)
    L["y_misconduct"] = misc.astype(int)
    L["y_bad"] = (noshow | sameday | misc).astype(int)
    sinc_mature = misc | (age_days > C.MISCONDUCT_MATURE_DAYS)
    L["bad_mature"] = sinc_mature.astype(int)
    L["y_faithful"] = (completed & ~misc).astype(int)
    L["faithful_mature"] = sinc_mature.astype(int)

    # 구매 보고 시점에 완료가 아직 수신되지 않은 구매(=완료 전 구매)는 그 제안 때문이 아니므로 제외 (광고 30건)
    purch = known("t_purch") & (out.t_paid <= out.t_purch)
    win = out.sector.map(C.PURCHASE_WINDOW_DAYS) + out.sector.map(C.PURCHASE_REPORT_BUFFER_DAYS)
    comp_age = (a - out.et_paid).dt.total_seconds() / 86400
    not_completed_final = (L.complete_mature == 1) & ~completed
    L["y_purchase"] = purch.astype(int)
    L["purchase_mature"] = (purch | not_completed_final | (completed & (comp_age > win))).astype(int)
    L["purchase_amount"] = out.purch_amount.where(purch, 0.0)

    # 돈: (판매자 대금 − 환불) × (1 − 운영비 20%) − 지급 리워드
    charged = out.charged_amount.where(known("t_charged"), 0.0)
    refunded = out.refunded_amount.where(known("t_refunded"), 0.0)
    paid = out.paid_amount.where(completed, 0.0)
    L["charged"] = charged
    L["refunded"] = refunded
    L["reward_paid"] = paid
    # 환불되면 대금과 운영비가 함께 사라지고, 지급한 리워드는 회수하지 않음 (운영 원칙 2절)
    L["margin"] = (charged - refunded) * (1 - C.OPERATING_COST_RATE) - paid
    L["srev_rel_stars"] = out.srev_rel_stars.where(known("t_srev"))
    L["as_of"] = a
    return L
