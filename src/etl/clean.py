"""정제 계층: 원시 로그 → 타입별 표.

원칙
- 중복 전송(event_id 동일)은 가장 먼저 수집된(ingest_time 최소) 행만 남긴다.
  → "그 시점에 알 수 있었던 정보"를 가장 이르게(=보수적으로 늦지 않게) 반영.
- 모든 시각은 KST naive datetime. 시점 판단은 항상 ingest_time.
- 앱 2.3(`reward`)과 2.4(`reward_amount`)의 보상 필드를 `reward_won` 하나로 통합.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def _to_kst_naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)


def load_events(raw_dir: Path = C.RAW) -> tuple[pd.DataFrame, dict]:
    """원시 이벤트를 읽고 중복을 제거한다. (events, 품질 통계) 반환."""
    with gzip.open(Path(raw_dir) / "events.jsonl.gz", "rt", encoding="utf-8") as f:
        ev = pd.DataFrame(json.loads(line) for line in f)
    stats = {"raw_rows": len(ev), "unique_event_id": ev.event_id.nunique()}
    ev["event_time"] = _to_kst_naive(ev["event_time"])
    ev["ingest_time"] = _to_kst_naive(ev["ingest_time"])
    ev = (ev.sort_values(["ingest_time", "event_id"], kind="mergesort")
            .drop_duplicates("event_id", keep="first")
            .reset_index(drop=True))
    stats["dedup_rows"] = len(ev)
    lag_h = (ev.ingest_time - ev.event_time).dt.total_seconds() / 3600
    stats["late_ingest_over_1h"] = int((lag_h > 1).sum())
    return ev, stats


# 이벤트 타입별로 반드시 있어야 하는 payload 필드 (잘린 데이터에서 타입이 비어 있어도 열을 보장)
PAYLOAD_FIELDS = {
    "contract_renewal_decided": ["renewed", "previous_fee_multiplier", "new_fee_multiplier"],
    "offer_sent": ["reward", "reward_amount", "reward_currency", "ad_length_seconds"],
    "meeting_scheduled": ["meeting_at", "mode"],
    "meeting_cancelled": ["cancelled_by", "reason_code"],
    "review_submitted": ["reviewer", "stars"],
    "purchase_reported": ["purchase_date", "amount", "reported_by"],
    "misconduct_confirmed": ["code"],
    "reward_paid": ["amount"], "seller_charged": ["amount"], "seller_refunded": ["amount", "reason"],
    "meeting_ended": ["duration_minutes", "completion_confirmed"],
    "ad_play_completed": ["watched_seconds", "verified_continuous"],
    "ad_play_abandoned": ["watched_seconds"],
    "app_session": ["duration_seconds"],
}


def _explode(ev: pd.DataFrame, etype: str) -> pd.DataFrame:
    d = ev[ev.event_type == etype].copy()
    p = pd.json_normalize(d.payload.tolist()) if len(d) else pd.DataFrame()
    p.index = d.index
    d = d.drop(columns=["payload"]).join(p)
    for f in PAYLOAD_FIELDS.get(etype, []):
        if f not in d.columns:
            d[f] = pd.Series(np.nan, index=d.index, dtype="object")
    return d.reset_index(drop=True)


def build_tables(ev: pd.DataFrame) -> dict[str, pd.DataFrame]:
    T: dict[str, pd.DataFrame] = {}
    base = ["event_id", "event_time", "ingest_time", "customer_id", "seller_id", "offer_id"]

    # 고객 (가입 시 정보). 백필 고객은 운영 전 가입.
    cu = _explode(ev, "customer_signup")
    cu["is_backfill"] = cu.get("source").eq("backfill_import")
    cu = cu.rename(columns={"event_time": "signup_time", "ingest_time": "signup_ingest"})
    cu = cu.sort_values("signup_ingest").drop_duplicates("customer_id", keep="first")
    T["customers"] = cu.drop(columns=["event_id", "seller_id", "offer_id", "event_type", "app_version"],
                             errors="ignore").reset_index(drop=True)

    se = _explode(ev, "seller_onboarded")
    se = se.rename(columns={"event_time": "onboard_time", "ingest_time": "onboard_ingest",
                            "fee_multiplier": "fee_multiplier_initial"})
    T["sellers"] = se.drop(columns=["event_id", "customer_id", "offer_id", "event_type", "app_version"],
                           errors="ignore").reset_index(drop=True)

    # 판매자 단가 배수 이력 (온보딩 + 계약 갱신)
    cr = _explode(ev, "contract_renewal_decided")
    fee = pd.concat([
        se[["seller_id", "onboard_ingest", "fee_multiplier_initial"]]
          .rename(columns={"onboard_ingest": "ingest_time", "fee_multiplier_initial": "fee_multiplier"}),
        cr[["seller_id", "ingest_time", "new_fee_multiplier", "renewed"]]
          .rename(columns={"new_fee_multiplier": "fee_multiplier"}),
    ], ignore_index=True).sort_values(["seller_id", "ingest_time"])
    T["seller_fee_history"] = fee.reset_index(drop=True)

    # 제안
    of = _explode(ev, "offer_sent")
    of["reward_won"] = of.get("reward_amount").combine_first(of.get("reward")).astype(float)
    of = of.rename(columns={"pulse_score": "pulse_v1", "pulse_group": "pulse_group_v1",
                            "policy_arm": "arm", "arm_probability": "propensity",
                            "event_time": "offer_time", "ingest_time": "offer_ingest"})
    of = of.drop(columns=["reward", "reward_amount", "event_type", "event_id"], errors="ignore")
    T["offers"] = of.sort_values("offer_ingest").reset_index(drop=True)

    # 제안 결과 이벤트 (긴 형식): 라벨·피처 계산의 원천
    outcome_types = ["offer_accepted", "offer_declined", "offer_expired", "meeting_scheduled",
                     "meeting_cancelled", "meeting_no_show", "meeting_checked_in", "meeting_ended",
                     "ad_play_started", "ad_play_completed", "ad_play_abandoned", "reward_paid",
                     "seller_charged", "seller_refunded", "misconduct_confirmed", "purchase_reported",
                     "review_submitted"]
    parts = {t: _explode(ev, t) for t in outcome_types}
    T["offer_events"] = (pd.concat([p[base + ["event_type"]] for p in parts.values()], ignore_index=True)
                         .sort_values("ingest_time").reset_index(drop=True))

    sch = parts["meeting_scheduled"][base + ["meeting_at", "mode"]].copy()
    sch["meeting_at"] = _to_kst_naive(sch["meeting_at"])
    T["meetings"] = sch

    canc = parts["meeting_cancelled"][base + ["cancelled_by", "reason_code"]].merge(
        sch[["offer_id", "meeting_at", "event_time", "ingest_time"]]
           .rename(columns={"event_time": "sched_event_time", "ingest_time": "sched_ingest_time"}),
        on="offer_id", how="left")
    # 데이터 이상: 취소의 event_time·ingest_time이 제안·미팅 예약보다 앞선 행이 약 1/3 있음 (인과적으로 불가능).
    # 취소는 예약 뒤에만 알 수 있으므로, 시각을 예약 시각 이후로 끌어올린다 (원래 값은 raw_* 로 보존).
    canc["raw_event_time"] = canc.event_time
    canc["raw_ingest_time"] = canc.ingest_time
    canc["time_fixed"] = canc.ingest_time < canc.sched_ingest_time
    canc["event_time"] = canc[["event_time", "sched_event_time"]].max(axis=1)
    canc["ingest_time"] = canc[["ingest_time", "sched_ingest_time"]].max(axis=1)
    canc["same_day"] = canc.event_time.dt.normalize() >= canc.meeting_at.dt.normalize()
    T["cancellations"] = canc

    rv = parts["review_submitted"][base + ["reviewer", "stars"]].copy()
    rv["stars"] = rv["stars"].astype(float)
    # 판매자 평가는 그 판매자의 "지금까지" 평균과 비교 (자기 자신 제외, ingest 순)
    sr = rv[rv.reviewer == "seller"].sort_values("ingest_time").copy()
    g = sr.groupby("seller_id")["stars"]
    prev_sum = g.cumsum() - sr["stars"]
    prev_n = g.cumcount()
    sr["seller_prev_mean"] = (prev_sum / prev_n.replace(0, np.nan))
    sr["rel_stars"] = sr["stars"] - sr["seller_prev_mean"]
    T["seller_reviews"] = sr.reset_index(drop=True)
    T["customer_reviews"] = rv[rv.reviewer == "customer"].reset_index(drop=True)

    pr = parts["purchase_reported"][base + ["purchase_date", "amount", "reported_by"]].copy()
    pr["purchase_date"] = pd.to_datetime(pr["purchase_date"])
    T["purchases"] = pr
    T["misconduct"] = parts["misconduct_confirmed"][base + ["code"]]
    T["paid"] = parts["reward_paid"][base + ["amount"]]
    T["charged"] = parts["seller_charged"][base + ["amount"]]
    T["refunded"] = parts["seller_refunded"][base + ["amount", "reason"]]
    T["meeting_ended"] = parts["meeting_ended"][base + ["duration_minutes", "completion_confirmed"]]
    T["ad_completed"] = parts["ad_play_completed"][base + ["watched_seconds", "verified_continuous"]]
    T["ad_abandoned"] = parts["ad_play_abandoned"][base + ["watched_seconds"]]

    ss = _explode(ev, "app_session")
    keep = ["customer_id", "event_time", "ingest_time", "duration_seconds"] + \
           [c for c in ss.columns if c.startswith("screens_viewed.")]
    ss = ss[keep].rename(columns=lambda c: c.replace("screens_viewed.", "scr_"))
    T["sessions"] = ss.sort_values("ingest_time").reset_index(drop=True)

    cust_misc = ev[ev.event_type.isin(["customer_flagged_for_review", "account_suspended"])]
    T["customer_flags"] = cust_misc[["customer_id", "event_type", "event_time", "ingest_time"]].reset_index(drop=True)
    return T


def load_matches(raw_dir: Path = C.RAW) -> pd.DataFrame:
    """매칭 결정 로그를 (결정 × 후보) 긴 형식으로."""
    rows = []
    with gzip.open(Path(raw_dir) / "match_decisions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            for c in d["candidates"]:
                rows.append((d["decision_id"], d["decision_time"], d["seller_id"], d["offer_id"],
                             d["chosen_customer_id"], c["customer_id"], c["potential_score"],
                             c["selection_probability"]))
    m = pd.DataFrame(rows, columns=["decision_id", "decision_time", "seller_id", "offer_id",
                                    "chosen_customer_id", "candidate_id", "potential_score",
                                    "selection_probability"])
    m["decision_time"] = _to_kst_naive(m["decision_time"])
    m["chosen"] = m.candidate_id == m.chosen_customer_id
    return m
