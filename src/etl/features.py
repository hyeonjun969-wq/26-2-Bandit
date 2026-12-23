"""시점 기준(as-of) 피처.

핵심 함수 `customer_features(T, out, queries)`:
  queries = DataFrame[customer_id, t]  →  각 (고객, 시각 t)에 대해 **ingest_time < t** 인 이벤트만으로 만든 피처.
  (t와 같은 시각에 수집된 이벤트도 제외: 제안 자신의 결과가 섞이지 않게)

구현: 고객별 이벤트 스트림을 ingest_time 순으로 쌓아 누적합을 만들고 merge_asof(strictly before)로 조회.
기간 피처(7일·30일)는 누적(t) − 누적(t − W).
같은 함수로 제안 시점 피처, 임의 시점의 Pulse 계산(데모의 score_pulse)을 모두 처리한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {"7d": pd.Timedelta(days=7), "30d": pd.Timedelta(days=30)}


# ---------------------------------------------------------------- 이벤트 스트림
def _rows(df: pd.DataFrame, tcol: str, **vals) -> pd.DataFrame:
    d = df[df[tcol].notna()]
    r = pd.DataFrame({"customer_id": d.customer_id.values, "t": d[tcol].values})
    for k, v in vals.items():
        r[k] = v.loc[d.index].values if isinstance(v, pd.Series) else v
    return r


def customer_stream(T: dict, out: pd.DataFrame) -> pd.DataFrame:
    """고객 이벤트를 (customer_id, t=ingest_time, 지표 열들) 긴 표로."""
    o = out
    is_ad = o.sector.eq("ad")
    is_cs = ~is_ad
    parts = [
        _rows(o, "offer_ingest", n_offer=1, n_offer_cs=is_cs.astype(int), n_offer_ad=is_ad.astype(int),
              n_offer_A=o.arm.eq("A").astype(int), n_offer_C=o.arm.eq("C").astype(int),
              offered_reward=o.reward_won),
        _rows(o, "t_response", n_resp=1,
              n_resp10=(o.response_minutes <= 10).astype(int),
              n_resp60=(o.response_minutes <= 60).astype(int),
              resp_min_sum=o.response_minutes.clip(upper=48 * 60)),
        _rows(o[is_cs], "t_accept", n_accept_cs=1),
        _rows(o[is_ad], "t_adstart", n_accept_ad=1),
        _rows(o, "t_decline", n_decline=1),
        _rows(o, "t_expire", n_expire=1),
        _rows(o, "t_paid", n_complete=1, n_complete_cs=is_cs.astype(int), n_complete_ad=is_ad.astype(int),
              n_complete_A=o.arm.eq("A").astype(int), n_complete_C=o.arm.eq("C").astype(int),
              reward_paid_sum=o.paid_amount),
        _rows(o, "t_noshow", n_noshow=1),
        _rows(o, "t_cancel", n_cancel=1, n_sameday_cancel=o.cancel_same_day.fillna(False).astype(int)),
        _rows(o, "t_misc", n_misconduct=1,
              n_misc_early_exit=o.misc_code.eq("reward_only_early_exit").astype(int),
              n_misc_false_info=o.misc_code.eq("false_profile_info").astype(int),
              n_misc_ad_abuse=o.misc_code.eq("ad_abuse_audit").astype(int)),
        _rows(o, "t_adabandon", n_ad_abandon=1),
        _rows(o[o.t_paid <= o.t_purch], "t_purch", n_purchase=1, n_purchase_cs=is_cs.astype(int), n_purchase_ad=is_ad.astype(int),
              purchase_amount_sum=o.purch_amount),
        _rows(o, "t_srev", n_srev=1, srev_rel_sum=o.srev_rel_stars.fillna(0),
              n_srev_high=(o.srev_rel_stars >= 0.5).astype(int),
              n_srev_vhigh=(o.srev_rel_stars >= 1.0).astype(int),
              n_srev_low=(o.srev_stars <= 2).astype(int)),
        _rows(o, "t_crev", n_crev=1, crev_stars_sum=o.crev_stars),
    ]
    ss = T["sessions"].copy()
    scr = [c for c in ss.columns if c.startswith("scr_")]
    sess = pd.DataFrame({"customer_id": ss.customer_id.values, "t": ss.ingest_time.values,
                         "n_session": 1, "dur_sum": ss.duration_seconds.values,
                         "n_long_session": (ss.duration_seconds >= 300).astype(int).values})
    for c in scr:
        sess[c] = ss[c].fillna(0).values
    parts.append(sess)
    # 활동 일수: (고객, 날짜)가 처음 알려진 시각에 1
    ss["day"] = ss.event_time.dt.normalize()
    days = ss.groupby(["customer_id", "day"], as_index=False).ingest_time.min()
    parts.append(pd.DataFrame({"customer_id": days.customer_id, "t": days.ingest_time, "n_active_day": 1}))
    fl = T["customer_flags"]
    parts.append(pd.DataFrame({"customer_id": fl.customer_id, "t": fl.ingest_time,
                               "n_flagged": fl.event_type.eq("customer_flagged_for_review").astype(int).values,
                               "n_suspended": fl.event_type.eq("account_suspended").astype(int).values}))
    S = pd.concat(parts, ignore_index=True).fillna(0)
    S["t"] = pd.to_datetime(S["t"])
    return S.sort_values(["t", "customer_id"], kind="mergesort").reset_index(drop=True)


def _cum(S: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in S.columns if c not in ("customer_id", "t")]
    C = S.copy()
    C[cols] = C.groupby("customer_id")[cols].cumsum()
    return C


def _asof(Ccum: pd.DataFrame, q: pd.DataFrame, tcol: str) -> pd.DataFrame:
    """q의 각 행(customer_id, tcol)에 대해 tcol보다 *엄격히 이전*의 누적값."""
    qq = q[["customer_id", tcol]].reset_index().rename(columns={tcol: "t"}).sort_values("t")
    m = pd.merge_asof(qq, Ccum, on="t", by="customer_id", allow_exact_matches=False)
    m = m.set_index("index").sort_index()
    return m.drop(columns=["customer_id", "t"]).fillna(0)


def _last_time(S: pd.DataFrame, flag: str, q: pd.DataFrame, tcol: str, et_col: str | None = None) -> pd.Series:
    d = S[S[flag] > 0][["customer_id", "t"]].copy()
    d["last"] = d["t"]
    qq = q[["customer_id", tcol]].reset_index().rename(columns={tcol: "t"}).sort_values("t")
    m = pd.merge_asof(qq, d.sort_values("t"), on="t", by="customer_id", allow_exact_matches=False)
    m = m.set_index("index").sort_index()
    return (q[tcol] - m["last"]).dt.total_seconds() / 86400


# ---------------------------------------------------------------- 고객 피처
def customer_features(T: dict, out: pd.DataFrame, queries: pd.DataFrame, tcol: str = "t",
                      S: pd.DataFrame | None = None) -> pd.DataFrame:
    if S is None:
        S = customer_stream(T, out)
    Ccum = _cum(S)
    q = queries[["customer_id", tcol]].copy()
    H = _asof(Ccum, q, tcol).add_prefix("h_")
    F = H.copy()
    for w, delta in WINDOWS.items():
        qw = q.copy()
        qw["tw"] = qw[tcol] - delta
        Fw = H.values - _asof(Ccum, qw, "tw").values
        Fw = pd.DataFrame(Fw, index=H.index, columns=[c.replace("h_", f"w{w}_", 1) for c in H.columns])
        keep = [c for c in Fw.columns if any(k in c for k in
                ("n_session", "dur_sum", "n_long_session", "n_active_day", "n_offer", "n_resp",
                 "n_complete", "n_decline", "n_expire", "n_noshow", "n_cancel", "n_misconduct",
                 "n_purchase", "n_srev_low", "scr_"))]
        F = F.join(Fw[keep])
    # 파생 비율 (사전 평활: 경험 적은 고객을 0/1로 몰지 않게)
    eps = 1.0
    F["r_accept"] = (F.h_n_accept_cs + F.h_n_accept_ad + 0.43 * eps) / (F.h_n_offer + eps)
    F["r_complete"] = (F.h_n_complete + 0.38 * eps) / (F.h_n_offer + eps)
    F["r_expire"] = (F.h_n_expire) / (F.h_n_offer + eps)
    F["r_resp10"] = F.h_n_resp10 / (F.h_n_resp + eps)
    F["mean_resp_min"] = F.h_resp_min_sum / F.h_n_resp.replace(0, np.nan)
    F["r_purchase_per_complete"] = F.h_n_purchase / (F.h_n_complete + eps)
    F["r_bad"] = (F.h_n_noshow + F.h_n_sameday_cancel + F.h_n_misconduct) / (F.h_n_accept_cs + eps)
    # 평가 0건이면 0에서 출발하도록 평활 (결측으로 두면 첫 호평 때 결측→값 전환으로 점수가 내려갈 수 있음)
    F["mean_srev_rel"] = F.h_srev_rel_sum / (F.h_n_srev + 2.0)
    F["mean_session_min_7d"] = F.w7d_dur_sum / 60 / F.w7d_n_session.replace(0, np.nan)
    # 리워드 민감도 단서: 후한(A) vs 짠(C) 제안에서의 완료율 차이 (배정이 무작위라 인과적 해석 가능)
    F["r_complete_A"] = (F.h_n_complete_A + 0.38) / (F.h_n_offer_A + 1)
    F["r_complete_C"] = (F.h_n_complete_C + 0.38) / (F.h_n_offer_C + 1)
    F["reward_sensitivity"] = F.r_complete_A - F.r_complete_C
    F["days_since_session"] = _last_time(S, "n_session", q, tcol)
    F["days_since_complete"] = _last_time(S, "n_complete", q, tcol)
    F["days_since_purchase"] = _last_time(S, "n_purchase", q, tcol)
    return F


def static_customer(T: dict, queries: pd.DataFrame, tcol: str = "t") -> pd.DataFrame:
    """가입 정보 (가입 정보가 수집된 뒤에만 사용)."""
    cu = T["customers"].set_index("customer_id")
    c = cu.reindex(queries.customer_id)
    c.index = queries.index
    known = c.signup_ingest < queries[tcol]
    F = pd.DataFrame(index=queries.index)
    F["cs_known"] = known.astype(int)
    F["cs_tenure_days"] = ((queries[tcol] - c.signup_time).dt.total_seconds() / 86400).where(known)
    F["cs_is_backfill"] = c.is_backfill.astype(float)
    for col in ["age", "car_age_years", "insurance_policies_held", "children",
                "need_insurance_selfreport", "need_car_selfreport"]:
        F[f"cs_{col}"] = pd.to_numeric(c[col], errors="coerce").where(known)
    F["cs_log_ins_budget"] = np.log1p(pd.to_numeric(c.insurance_budget_monthly, errors="coerce")).where(known)
    F["cs_log_car_budget"] = np.log1p(pd.to_numeric(c.car_budget, errors="coerce")).where(known)
    for col in ["married", "car_owned"]:
        F[f"cs_{col}"] = c[col].astype(float).where(known)
    for col in ["gender", "region", "income_band", "occupation", "signup_channel", "device_os", "mbti"]:
        F[f"cat_{col}"] = c[col].where(known)
    F["cat_interest_tags"] = c.interest_tags.where(known)
    return F


# ---------------------------------------------------------------- 제안 피처
def offer_features(T: dict, out: pd.DataFrame, S: pd.DataFrame | None = None) -> pd.DataFrame:
    """제안마다 제안 수집 시각(offer_ingest) 직전까지의 정보로 만든 피처."""
    q = out[["offer_id", "customer_id", "seller_id", "offer_ingest"]].copy()
    F = customer_features(T, out, q.rename(columns={"offer_ingest": "t"}), "t", S=S)
    F = F.join(static_customer(T, q.rename(columns={"offer_ingest": "t"}), "t"))
    # 판매자 단가 배수 (그 시점에 유효한 값)
    fee = T["seller_fee_history"].sort_values("ingest_time")
    qq = q[["seller_id", "offer_ingest"]].reset_index().sort_values("offer_ingest")
    m = pd.merge_asof(qq, fee[["seller_id", "ingest_time", "fee_multiplier"]],
                      left_on="offer_ingest", right_on="ingest_time", by="seller_id")
    F["fee_multiplier"] = m.set_index("index").sort_index()["fee_multiplier"]
    ctx = out[["offer_id", "customer_id", "seller_id", "sector", "condition", "offer_time", "offer_ingest",
               "arm", "propensity", "reward_won", "pulse_v1", "pulse_group_v1", "expires_in_hours"]]
    F = ctx.join(F)
    F["hour"] = F.offer_time.dt.hour
    F["dow"] = F.offer_time.dt.dayofweek
    return F
