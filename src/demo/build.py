"""웹데모 데이터 빌드: 원시 로그 → (Pulse·정책 어댑터) → demo/data/demo_data.js

    python -m src.demo.build

출력 규격 (window.DEMO_DATA)
    meta        모델 이름, 기간, 주(week) 목록, 가상 이벤트 종류, 대표 조건
    sellers     기존 판매자 75명: 특성 + 월별 '성공 고객 프로필'(적합도 계산용)
    pop         고객 전체의 특성 구간 분포 (적합도의 기준선)
    pool        매칭 후보 고객 표본: 가린 ID, 공개/구매 후 정보, 특성 구간, 주별 Pulse, 주별 사건, 가상 이벤트 결과
    timelines   고객 예시: 최초 Pulse → 사건마다 Pulse·구매확률·불성실확률·요인·리워드(정책 확률) 변화
시점 원칙: 모든 Pulse·정책 입력은 그 시각 직전까지 수집된(ingest_time) 정보만 사용.
판매자 프로필은 월초마다 그 시점까지 확정된 결과로만 다시 만든다(재생 중 미래 결과 사용 금지).
"""
from __future__ import annotations

import importlib
import json
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from ..etl import config as C
from ..pulse import score as SC
from . import config as DC

ARMS = ["A", "B", "C"]
SECTORS = ["insurance", "car", "ad"]


def _load(spec, *args):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)(*args)


def _group(v1):
    v = np.where(np.isnan(v1), 50.0, v1)
    return np.where(v >= C.PULSE_GROUP_CUTS[1], "high", np.where(v >= C.PULSE_GROUP_CUTS[0], "mid", "low"))


def _r(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


# ---------------------------------------------------------------- 고객 특성 구간 (적합도용)
def customer_bins(cu: pd.DataFrame) -> pd.DataFrame:
    b = pd.DataFrame({"customer_id": cu.customer_id})
    age = pd.to_numeric(cu.age, errors="coerce")
    b["age"] = (np.clip(age // 10 * 10, 20, 60)).astype("Int64").astype(str) + "대"
    b["gender"] = cu.gender.fillna("?")
    b["region"] = cu.region.fillna("?")
    b["income"] = cu.income_band.fillna("?")
    b["job"] = cu.occupation.fillna("?")
    b["married"] = np.where(cu.married.astype(bool), "기혼", "미혼")
    ch = pd.to_numeric(cu.children, errors="coerce").fillna(0)
    b["kids"] = np.where(ch >= 2, "2명+", np.where(ch == 1, "1명", "없음"))
    b["car"] = np.where(cu.car_owned.astype(bool), "차 있음", "차 없음")
    for col, name in [("need_insurance_selfreport", "need_ins"), ("need_car_selfreport", "need_car")]:
        v = pd.to_numeric(cu[col], errors="coerce")
        b[name] = pd.cut(v, [-1, .2, .4, .6, .8, 2], labels=["매우 낮음", "낮음", "보통", "높음", "매우 높음"]).astype(str)
    v = pd.to_numeric(cu.insurance_budget_monthly, errors="coerce")
    b["ins_budget"] = pd.cut(v, [-1, 5e4, 1e5, 2e5, 1e12], labels=["~5만", "5~10만", "10~20만", "20만~"]).astype(str)
    v = pd.to_numeric(cu.car_budget, errors="coerce")
    b["car_budget"] = pd.cut(v, [-1, 1.5e7, 3e7, 5e7, 1e13], labels=["~1500만", "1500~3000만", "3000~5000만", "5000만~"]).astype(str)
    tags = cu.interest_tags.map(lambda v: list(v) if isinstance(v, (list, np.ndarray)) else
                                (str(v).split("|") if isinstance(v, str) and v else []))
    b["tags"] = tags
    return b


BIN_FEATS = ["age", "gender", "region", "income", "job", "married", "kids", "car", "need_ins", "need_car",
             "ins_budget", "car_budget"]
FEAT_KO = {"age": "연령대", "gender": "성별", "region": "지역", "income": "소득", "job": "직업", "married": "결혼",
           "kids": "자녀", "car": "차량", "need_ins": "보험 니즈", "need_car": "자동차 니즈",
           "ins_budget": "보험 예산(월)", "car_budget": "자동차 예산", "tags": "관심사"}


def profile_counts(bins: pd.DataFrame, weights: pd.Series) -> dict:
    """가중 고객 집합의 특성 구간 분포 {feat: {bin: w}} + 전체 가중치 W."""
    d = bins.set_index("customer_id").reindex(weights.index)
    w = weights.to_numpy(float)
    prof = {}
    for f in BIN_FEATS:
        s = pd.Series(w, index=d[f].to_numpy()).groupby(level=0).sum()
        prof[f] = {k: round(float(v), 2) for k, v in s.items() if v > 0}
    tg = pd.Series(w, index=d.index).repeat(d.tags.map(len).to_numpy())
    tl = np.concatenate([np.array(t, dtype=object) for t in d.tags if len(t)]) if d.tags.map(len).sum() else []
    prof["tags"] = {k: round(float(v), 2) for k, v in pd.Series(tg.to_numpy(), index=tl).groupby(level=0).sum().items()}
    return {"W": round(float(w.sum()), 2), "bins": prof}


def seller_profiles(out: pd.DataFrame, bins: pd.DataFrame, cutoffs) -> dict:
    """판매자별 '성공 고객' 프로필을 월초 cutoff마다. 성공 = 유효 완료(불성실 아님) 1점 + 구매 3점.
    cutoff 시점까지 수집된 결과만 사용."""
    res = {}
    for sid, g in out.groupby("seller_id"):
        per = []
        for cut in cutoffs:
            comp = g.t_paid.lt(cut) & ~g.t_misc.lt(cut)
            buy = g.t_purch.lt(cut) & g.t_paid.notna()
            w = comp.astype(float) + 3 * buy.astype(float)
            w = w[w > 0]
            ww = pd.Series(w.to_numpy(), index=g.customer_id[w.index].to_numpy()).groupby(level=0).sum()
            per.append(profile_counts(bins, ww) if len(ww) else {"W": 0, "bins": {}})
        res[sid] = per
    return res


# ---------------------------------------------------------------- 가상 이벤트
def whatif_stream(S: pd.DataFrame, customers, t: pd.Timestamp, rows: dict) -> pd.DataFrame:
    add = pd.DataFrame({"customer_id": list(customers), "t": t})
    for c in S.columns:
        if c not in ("customer_id", "t"):
            add[c] = float(rows.get(c, 0))
    return pd.concat([S, add], ignore_index=True).sort_values(["t", "customer_id"], kind="mergesort").reset_index(drop=True)


def policy_ctx(sector, list_fee, scores, snap):
    return pd.DataFrame({"sector": sector, "pulse_group_v1": _group(snap.pulse_v1.to_numpy(float)),
                         "pulse_star": scores.pulse.to_numpy(), "p_buy": scores.p_buy.to_numpy(),
                         "p_bad": scores.p_bad.to_numpy(), "r_accept": snap.r_accept.to_numpy(),
                         "list_fee": np.asarray(list_fee, float)})


def reward_pack(pr: pd.DataFrame, i: int) -> dict:
    p = [round(float(pr[f"prob_{a}"].iloc[i]), 3) for a in ARMS]
    r = [int(round(float(pr[f"exp_reward_{a}"].iloc[i]))) for a in ARMS]
    return {"p": p, "r": r, "e": int(round(sum(x * y for x, y in zip(p, r))))}


# ---------------------------------------------------------------- 메인
def main():
    t0 = time.time()
    rng = np.random.default_rng(DC.SEED)
    T, out, S, F = SC.build_all()
    print(f"[build] tables {time.time() - t0:.0f}s", file=sys.stderr)
    pulse = _load(DC.PULSE, T, out, S)
    policy = _load(DC.POLICY)

    cu = T["customers"].copy()
    bins = customer_bins(cu)
    weeks = pd.date_range(DC.WEEK_START, C.DATA_END, freq="7D")
    week_end = [min(w + pd.Timedelta(days=7) - pd.Timedelta(seconds=1), C.DATA_END) for w in weeks]
    nW = len(weeks)

    def widx(ts):
        ts = pd.to_datetime(ts)
        return np.clip(np.searchsorted(np.array(week_end, dtype="datetime64[ns]"), ts.to_numpy(), side="left"), 0, nW - 1)

    # ---- 고객 선택: 타임라인 예시 + 매칭 풀
    o = out.copy()
    o["is_cs"] = o.sector.ne("ad")
    agg = o.groupby("customer_id").agg(n_offer=("offer_id", "size"), n_cs=("is_cs", "sum"),
                                       n_buy=("t_purch", lambda s: s.notna().sum()),
                                       n_noshow=("t_noshow", lambda s: s.notna().sum()),
                                       n_misc=("t_misc", lambda s: s.notna().sum()),
                                       n_comp=("t_paid", lambda s: s.notna().sum()))
    agg = agg.join(cu.set_index("customer_id").is_backfill)
    ok = agg[(agg.n_offer.between(5, 30)) & (agg.n_cs >= 2)]
    picks = []
    for cond, n in [(ok.n_buy > 0, 8), (ok.n_noshow > 0, 6), (ok.n_misc > 0, 4),
                    ((ok.n_comp >= 4) & (ok.n_buy == 0) & (ok.n_noshow == 0), 6), (~ok.is_backfill.astype(bool), 8)]:
        cand = [c for c in ok.index[cond] if c not in picks]
        picks += list(rng.choice(cand, min(n, len(cand)), replace=False))
    tl_ids = picks[:DC.N_TIMELINE]
    rest = [c for c in agg.index if c not in set(tl_ids)]
    pool_ids = tl_ids + list(rng.choice(rest, DC.POOL_SIZE - len(tl_ids), replace=False))

    # ---- 주별 Pulse (풀)
    q = pd.DataFrame([(c, w) for w in week_end for c in pool_ids], columns=["customer_id", "t"])
    snap = pulse.snapshot(q.customer_id, q.t)
    sc = pulse.score(snap)
    cu_i = cu.set_index("customer_id")
    known = (cu_i.signup_ingest.reindex(q.customer_id).to_numpy() < q.t.to_numpy())
    P = np.where(known, sc.pulse.to_numpy(), np.nan).reshape(nW, len(pool_ids)).T
    print(f"[build] weekly pulse {time.time() - t0:.0f}s", file=sys.stderr)

    # ---- 현재 시점 상태 + 가상 이벤트 (풀 전체)
    now = pd.Timestamp(DC.NOW)
    tev = now - pd.Timedelta(hours=1)
    snap0 = pulse.snapshot(pool_ids, [now] * len(pool_ids))
    sc0 = pulse.score(snap0)
    drv0 = pulse.drivers(snap0)
    wi = {}
    wi_ctx = {}
    for key, spec in DC.WHATIF.items():
        S2 = whatif_stream(S, pool_ids, tev, spec["rows"])
        sn = pulse.snapshot(pool_ids, [now] * len(pool_ids), S=S2)
        sn["pulse_v1"] = np.clip(sn.pulse_v1.fillna(50.0) + spec["v1"], 0, 100)
        s2 = pulse.score(sn)
        wi[key] = (s2, pulse.drivers(sn))
        wi_ctx[key] = sn
    print(f"[build] what-if {time.time() - t0:.0f}s", file=sys.stderr)

    # ---- 주별 사건 (풀) : 판매자 화면의 사건 피드
    po = o[o.customer_id.isin(set(pool_ids))]
    evs = []
    for col, typ, cond in [("t_paid", "complete", po.is_cs), ("t_noshow", "noshow", None),
                           ("t_cancel", "cancel", po.cancel_same_day.fillna(False).astype(bool)),
                           ("t_misc", "misconduct", None), ("t_purch", "purchase", None),
                           ("t_srev", "low_review", po.srev_stars.le(2)),
                           ("t_srev", "good_review", po.srev_rel_stars.ge(0.5)), ("t_expire", "expire", po.is_cs)]:
        m = po[col].notna() & (po[col] <= C.DATA_END)
        if cond is not None:
            m &= cond
        d = po[m]
        evs.append(pd.DataFrame({"customer_id": d.customer_id, "w": widx(d[col]), "type": typ,
                                 "sector": d.sector, "seller": d.seller_id}))
    E = pd.concat(evs)
    ev_by = {c: g[["w", "type", "sector"]].values.tolist() for c, g in E.groupby("customer_id")}

    # 섹터 보상 완료 주 (보험·자동차는 보상 1회 후 제안 불가), 이용 정지 주
    rew = o[o.is_cs & o.t_paid.notna()].groupby(["customer_id", "sector"]).t_paid.min().unstack()
    susp = T["customer_flags"]
    susp = susp[susp.event_type.eq("account_suspended")].groupby("customer_id").ingest_time.min()

    # ---- 매칭 풀 직렬화
    mbti = cu_i.mbti
    pool = []
    b_i = bins.set_index("customer_id")
    for j, c in enumerate(pool_ids):
        r = cu_i.loc[c]
        rw = {s: (int(widx(pd.Series([rew.loc[c, s]]))[0]) if c in rew.index and s in rew.columns
                  and pd.notna(rew.loc[c, s]) else None) for s in ["insurance", "car"]}
        whatif = {}
        for key in DC.WHATIF:
            s2, d2 = wi[key]
            whatif[key] = _r(s2.pulse.iloc[j])
        pool.append({
            "id": c, "mask": c[:3] + "**" + c[-2:],
            "private": {"occupation": r.occupation, "income": r.income_band, "married": bool(r.married),
                        "children": int(r.children) if pd.notna(r.children) else None,
                        "car_owned": bool(r.car_owned), "need_ins": _r(r.need_insurance_selfreport, 2),
                        "need_car": _r(r.need_car_selfreport, 2),
                        "ins_budget": int(r.insurance_budget_monthly) if pd.notna(r.insurance_budget_monthly) else None,
                        "car_budget": int(r.car_budget) if pd.notna(r.car_budget) else None,
                        "mbti": r.mbti if isinstance(r.mbti, str) else None,
                        "signup": str(pd.Timestamp(r.signup_time).date())},
            "age": int(r.age) if pd.notna(r.age) else None, "mbti": r.mbti if isinstance(r.mbti, str) else None,
            "bins": [b_i.at[c, f] for f in BIN_FEATS], "tags": b_i.at[c, "tags"],
            "known_w": int(widx(pd.Series([r.signup_ingest]))[0]) if r.signup_ingest > week_end[0] else 0,
            "rewarded_w": rw,
            "susp_w": int(widx(pd.Series([susp[c]]))[0]) if c in susp.index else None,
            "pulse_w": [None if np.isnan(x) else int(round(float(x))) for x in P[j]],
            "now": {"pulse": _r(sc0.pulse.iloc[j]), "p_buy": _r(sc0.p_buy.iloc[j], 4),
                    "p_bad": _r(sc0.p_bad.iloc[j], 4), "drivers": drv0[j],
                    "v1": _r(snap0.pulse_v1.iloc[j])},
            "events": ev_by.get(c, []),
            "whatif": whatif,
        })

    # ---- 고객 타임라인
    timelines = []
    tl_set = set(tl_ids)
    to = o[o.customer_id.isin(tl_set)]
    seller_lab = T["sellers"].set_index("seller_id")
    rows = []
    for _, x in to.iterrows():
        sec = x.sector
        base = {"offer": x.offer_id, "sector": sec, "seller": x.seller_id, "cond": x.condition}
        rows.append((x.customer_id, x.offer_ingest, "offer", {**base, "arm": x.arm, "reward": _r(x.reward_won, 0),
                                                              "v1": _r(x.pulse_v1)}))
        for col, typ in [("t_accept", "accept"), ("t_adstart", "adstart"), ("t_decline", "decline"),
                         ("t_expire", "expire"), ("t_paid", "complete"), ("t_noshow", "noshow"),
                         ("t_cancel", "cancel"), ("t_misc", "misconduct"), ("t_purch", "purchase"),
                         ("t_srev", "review"), ("t_adabandon", "adabandon")]:
            if pd.notna(x[col]) and x[col] <= C.DATA_END:
                extra = {}
                if typ == "review":
                    extra = {"stars": _r(x.srev_stars, 0), "rel": _r(x.srev_rel_stars, 2)}
                if typ == "purchase":
                    extra = {"amount": _r(x.purch_amount, 0)}
                if typ == "cancel":
                    extra = {"same_day": bool(x.cancel_same_day)}
                if typ == "misconduct":
                    extra = {"code": x.misc_code}
                if typ == "complete":
                    extra = {"paid": _r(x.paid_amount, 0)}
                rows.append((x.customer_id, x[col], typ, {**base, **extra}))
    for c in tl_ids:
        first = min([r[1] for r in rows if r[0] == c], default=C.DATA_END)
        k0 = max(min(pd.Timestamp(cu_i.at[c, "signup_ingest"]), first - pd.Timedelta(minutes=1)), pd.Timestamp(C.LOG_START))
        rows.append((c, k0, "start", {}))
        for wk in weeks[1:]:
            if wk > k0:
                rows.append((c, wk, "week", {}))
    R = pd.DataFrame(rows, columns=["customer_id", "t", "type", "info"]).sort_values(["customer_id", "t"], kind="mergesort")
    R = R.reset_index(drop=True)
    # 사건 '직후' 점수 (그 사건이 수집된 다음 순간). 제안 시점 정책 맥락은 제안 '직전' 정보.
    qt = R.t + pd.Timedelta(seconds=1)
    sn = pulse.snapshot(R.customer_id, qt)
    sR = pulse.score(sn)
    dR = pulse.drivers(sn)
    off = R.type.eq("offer").to_numpy()
    snb = pulse.snapshot(R.customer_id[off], R.t[off])
    sb = pulse.score(snb)
    base_rw = T["offers"].set_index("offer_id").base_reward
    lf = np.array([float(base_rw.at[i["offer"]]) * 10 for i in R["info"][off]])
    sec_off = np.array([i["sector"] for i in R["info"][off]])
    snb2 = snb.copy()
    snb2["pulse_v1"] = [i["v1"] if i["v1"] is not None else np.nan for i in R["info"][off]]
    pr_off = policy.choose(policy_ctx(sec_off, lf, sb, snb2))
    # 매 시점 '지금 제안하면' 섹터별 정책 리워드
    pr_now = {}
    for s in SECTORS:
        pr_now[s] = policy.choose(policy_ctx(np.repeat(s, len(R)), np.repeat(DC.REP_CONDITION[s][1], len(R)), sR, sn))
    # 가상 이벤트 후 정책 (타임라인 고객, 현재 시점)
    tl_idx = [pool_ids.index(c) for c in tl_ids]
    wi_pol = {}
    for key in DC.WHATIF:
        s2, _ = wi[key]
        sub_sn = wi_ctx[key].iloc[tl_idx]
        sub_sc = s2.iloc[tl_idx]
        wi_pol[key] = {s: policy.choose(policy_ctx(np.repeat(s, len(tl_idx)), np.repeat(DC.REP_CONDITION[s][1], len(tl_idx)),
                                                   sub_sc, sub_sn)) for s in SECTORS}
    base_pol = {s: policy.choose(policy_ctx(np.repeat(s, len(tl_idx)), np.repeat(DC.REP_CONDITION[s][1], len(tl_idx)),
                                            sc0.iloc[tl_idx], snap0.iloc[tl_idx])) for s in SECTORS}

    oi = np.cumsum(off) - 1
    for k, c in enumerate(tl_ids):
        idx = np.where(R.customer_id.to_numpy() == c)[0]
        pts = []
        for i in idx:
            info = dict(R["info"].iloc[i])
            p = {"t": R.t.iloc[i].strftime("%Y-%m-%d %H:%M"), "type": R.type.iloc[i], "info": info,
                 "pulse": _r(sR.pulse.iloc[i]), "p_buy": _r(sR.p_buy.iloc[i], 4), "p_bad": _r(sR.p_bad.iloc[i], 4),
                 "v1": _r(sn.pulse_v1.iloc[i]), "drivers": dR[i],
                 "now": {s: reward_pack(pr_now[s], i) for s in SECTORS}}
            if off[i]:
                j = oi[i]
                p["policy"] = reward_pack(pr_off, j)
                p["pulse_before"] = _r(sb.pulse.iloc[j])
            pts.append(p)
        j = pool_ids.index(c)
        whatif = {}
        for key in DC.WHATIF:
            s2, d2 = wi[key]
            whatif[key] = {"pulse": _r(s2.pulse.iloc[j]), "p_buy": _r(s2.p_buy.iloc[j], 4), "p_bad": _r(s2.p_bad.iloc[j], 4),
                           "v1": _r(wi_ctx[key].pulse_v1.iloc[j]), "drivers": d2[j],
                           "now": {s: reward_pack(wi_pol[key][s], k) for s in SECTORS}}
        cat = ("구매 경험" if agg.at[c, "n_buy"] > 0 else "불성실" if agg.at[c, "n_misc"] > 0 else
               "노쇼" if agg.at[c, "n_noshow"] > 0 else "신규 가입" if not bool(agg.at[c, "is_backfill"]) else "완료만 반복")
        timelines.append({"id": c, "mask": c[:3] + "**" + c[-2:], "category": cat, "points": pts,
                          "now": {"pulse": _r(sc0.pulse.iloc[j]), "v1": _r(snap0.pulse_v1.iloc[j]), "drivers": drv0[j],
                                  "rewards": {s: reward_pack(base_pol[s], k) for s in SECTORS}},
                          "whatif": whatif})
    print(f"[build] timelines {time.time() - t0:.0f}s", file=sys.stderr)

    # ---- 판매자
    cutoffs = [pd.Timestamp(m) for m in ["2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01",
                                         "2026-07-01"]] + [C.DATA_END + pd.Timedelta(seconds=1)]
    profs = seller_profiles(out, bins, cutoffs)
    st = o.groupby("seller_id").agg(n_offer=("offer_id", "size"), n_comp=("t_paid", lambda s: s.notna().sum()),
                                    n_buy=("t_purch", lambda s: s.notna().sum()))
    sellers = []
    for _, s in T["sellers"].iterrows():
        price = s.monthly_premium_won if s.sector == "insurance" else s.product_price_won
        sellers.append({"id": s.seller_id, "sector": s.sector, "product_line": s.product_line,
                        "price": _r(price, 0), "age_min": int(s.target_age_min), "age_max": int(s.target_age_max),
                        "gender": s.target_gender if isinstance(s.target_gender, str) else "ALL",
                        "region": s.office_region if isinstance(s.office_region, str) else None,
                        "mbti": s.advisor_mbti if isinstance(s.advisor_mbti, str) else None,
                        "exp": _r(s.advisor_experience_years, 0),
                        "stats": {k: int(st.at[s.seller_id, k]) if s.seller_id in st.index else 0
                                  for k in ["n_offer", "n_comp", "n_buy"]},
                        "profiles": profs.get(s.seller_id, [{"W": 0, "bins": {}}] * len(cutoffs))})
    # 고객 전체 분포 (가입 정보 기준)
    pop = profile_counts(bins, pd.Series(1.0, index=bins.customer_id))
    comp = pd.read_csv(C.RAW / "reference" / "mbti_compat.csv", index_col=0, encoding="utf-8-sig")

    cut_w = [int(widx(pd.Series([c - pd.Timedelta(seconds=1)]))[0]) for c in cutoffs]
    data = {
        "meta": {"built": datetime.now().strftime("%Y-%m-%d %H:%M"), "pulse_model": pulse.name, "policy": policy.name,
                 "data_end": str(C.DATA_END), "now": str(DC.NOW),
                 "weeks": [w.strftime("%m/%d") for w in weeks], "profile_cut_w": cut_w,
                 "profile_cuts": [str(c.date()) for c in cutoffs],
                 "whatif": {k: v["label"] for k, v in DC.WHATIF.items()},
                 "rep_condition": DC.REP_CONDITION, "bin_feats": BIN_FEATS, "feat_ko": FEAT_KO,
                 "group_cuts": list(C.PULSE_GROUP_CUTS), "n_customers": int(len(cu)), "pool_size": len(pool_ids),
                 "pulse_ref_mean": _r(np.nanmean(P[:, -1]))},
        "sellers": sellers, "pop": pop,
        "mbti_compat": {r: {c: int(comp.at[r, c]) for c in comp.columns} for r in comp.index},
        "pool": pool, "timelines": timelines,
    }
    DC.OUT_DIR.mkdir(parents=True, exist_ok=True)
    js = "window.DEMO_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str) + ";\n"
    (DC.OUT_DIR / "demo_data.js").write_text(js, encoding="utf-8")
    print(f"[build] saved {DC.OUT_DIR / 'demo_data.js'} ({len(js) / 1e6:.1f} MB) {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
