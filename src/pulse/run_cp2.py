"""CP2: Pulse 후보 학습·비교. 결과는 artifacts/cp2/ 에 저장.

    python -m src.pulse.run_cp2
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ..etl import clean, config as C, labels as LB, features as FE
from . import data as D, evaluate as E, models as M, snapshot as SN

ART = C.ROOT / "artifacts" / "cp2"
EVAL_START = pd.Timestamp("2026-05-01")
KAPPA_GRID = [0, 1, 2, 3, 5, 8, 12, 20]


def sincere_mask(d):
    return (d.bad_mature.eq(1) & d.y_accept.eq(1) & d.sector.ne("ad")).to_numpy()


def select_kappa(F, out):
    """1~2월 학습(2/28 시점 라벨) → 3월 검증(4/30 시점 라벨). 구매 AUC + 성실 AUC 합이 최대인 κ."""
    vstart = pd.Timestamp("2026-03-01")
    Lv = LB.labels_as_of(out, vstart - pd.Timedelta(seconds=1))
    Lt = LB.labels_as_of(out, C.TRAIN_END)
    Ftr = F[F.offer_time < vstart]
    Fva = F[(F.offer_time >= vstart) & (F.offer_time < pd.Timestamp("2026-04-01"))]
    va = Fva.merge(Lt, on="offer_id")
    cols = [c for c in D.customer_feature_cols(F, sensitive=False)
            if c not in M.POLICY_DEPENDENT + M.REDUNDANT] + ["pulse_v1"]
    m = M.Composite("tune", cols, 0, monotone=True).fit(Ftr, Lv)
    pb, pdd = m.components(va)
    rows = []
    b = va.purchase_mature.eq(1).to_numpy(); s = sincere_mask(va)
    for k in KAPPA_GRID:
        raw = M._log(pb) + k * M._log(1 - pdd)
        rows.append({"kappa": k, "auc_purchase": roc_auc_score(va.y_purchase[b], raw[b]),
                     "auc_sincere": 1 - roc_auc_score(va.y_bad[s], raw[s])})
    t = pd.DataFrame(rows); t["sum"] = t.auc_purchase + t.auc_sincere
    v1 = va.pulse_v1.to_numpy()
    t.attrs["v1"] = {"auc_purchase": roc_auc_score(va.y_purchase[b], v1[b]),
                     "auc_sincere": 1 - roc_auc_score(va.y_bad[s], v1[s])}
    return float(t.loc[t["sum"].idxmax(), "kappa"]), t


V1_DELTA = {"complete_cs": 8, "purchase_cs": 10, "high_review": 10, "low_review": -5, "noshow": -15,
            "misconduct": -25, "expire": -0.5, "complete_ad": 0.3, "decline": 0, "avg_review": 0}

ACTIONS = {  # 행동 → 증가시킬 피처
    "decline": ["h_n_offer", "h_n_decline", "h_n_resp", "w7d_n_offer", "w30d_n_offer", "w7d_n_decline",
                "w30d_n_decline"],
    "expire": ["h_n_offer", "h_n_expire", "w7d_n_offer", "w30d_n_offer", "w7d_n_expire", "w30d_n_expire"],
    "complete_cs": ["h_n_offer", "h_n_offer_cs", "h_n_resp", "h_n_accept_cs", "h_n_complete", "h_n_complete_cs",
                    "w7d_n_offer", "w30d_n_offer", "w7d_n_complete", "w30d_n_complete", "w7d_n_complete_cs",
                    "w30d_n_complete_cs"],
    "complete_ad": ["h_n_offer", "h_n_offer_ad", "h_n_resp", "h_n_accept_ad", "h_n_complete", "h_n_complete_ad",
                    "w7d_n_offer", "w30d_n_offer", "w7d_n_complete", "w30d_n_complete", "w7d_n_complete_ad",
                    "w30d_n_complete_ad"],
    "noshow": ["h_n_offer", "h_n_offer_cs", "h_n_resp", "h_n_accept_cs", "h_n_noshow", "w7d_n_offer", "w30d_n_offer",
               "w7d_n_noshow", "w30d_n_noshow"],
    "purchase_cs": ["h_n_purchase", "h_n_purchase_cs", "w7d_n_purchase", "w30d_n_purchase", "w7d_n_purchase_cs",
                    "w30d_n_purchase_cs"],
    "misconduct": ["h_n_misconduct", "h_n_misc_early_exit", "w7d_n_misconduct", "w30d_n_misconduct"],
    "high_review": ["h_n_srev", "h_n_srev_high", "h_n_srev_vhigh"],
    "low_review": ["h_n_srev", "h_n_srev_low", "w7d_n_srev_low", "w30d_n_srev_low"],
    "avg_review": ["h_n_srev"],
}
REL = {"high_review": 1.5, "low_review": -1.5, "avg_review": 0.0}

# (비교할 행동, 기준 행동): 같은 제안을 받은 뒤 무엇을 했느냐만 다르게
CONTRASTS = [("상담 완료 vs 거절", ["complete_cs"], ["decline"]),
             ("광고 끝까지 시청 vs 거절", ["complete_ad"], ["decline"]),
             ("상담 후 구매 vs 상담만", ["complete_cs", "purchase_cs"], ["complete_cs"]),
             ("판매자 높은 평가 vs 보통 평가", ["complete_cs", "high_review"], ["complete_cs", "avg_review"]),
             ("판매자 낮은 평가 vs 보통 평가", ["complete_cs", "low_review"], ["complete_cs", "avg_review"]),
             ("노쇼 vs 상담 완료", ["noshow"], ["complete_cs"]),
             ("불성실 판정 vs 상담 완료", ["complete_cs", "misconduct"], ["complete_cs"]),
             ("무응답(만료) vs 거절", ["expire"], ["decline"])]


def apply_actions(d, acts):
    d = d.copy()
    for a in acts:
        for c in ACTIONS[a]:
            if c in d:
                d[c] = d[c] + 1
        if a in REL:
            d["h_srev_rel_sum"] = d["h_srev_rel_sum"] + REL[a]
        d["pulse_v1"] = (d["pulse_v1"] + V1_DELTA[a]).clip(0, 100)
    eps = 1.0
    d["r_accept"] = (d.h_n_accept_cs + d.h_n_accept_ad + 0.43 * eps) / (d.h_n_offer + eps)
    d["r_complete"] = (d.h_n_complete + 0.38 * eps) / (d.h_n_offer + eps)
    d["r_expire"] = d.h_n_expire / (d.h_n_offer + eps)
    d["r_purchase_per_complete"] = d.h_n_purchase / (d.h_n_complete + eps)
    d["r_bad"] = (d.h_n_noshow + d.h_n_sameday_cancel + d.h_n_misconduct) / (d.h_n_accept_cs + eps)
    d["mean_srev_rel"] = d.h_srev_rel_sum / (d.h_n_srev + 2.0)
    return d


def whatif_table(ev, fitted, names):
    out = {}
    for label, a, b in CONTRASTS:
        da, db = apply_actions(ev, a), apply_actions(ev, b)
        row = {"v1": float(np.mean((da.pulse_v1 - db.pulse_v1)))}
        for n in names:
            m = fitted[n]
            pa, pb = m.to_pulse(m.score(da)), m.to_pulse(m.score(db))
            row[n] = {"mean": float(np.mean(pa - pb)), "share_down": float(np.mean(pa < pb - 1e-9)),
                      "share_up": float(np.mean(pa > pb + 1e-9))}
        out[label] = row
    return out


def main():
    ART.mkdir(parents=True, exist_ok=True)
    ev_, _ = clean.load_events()
    T = clean.build_tables(ev_)
    out = LB.outcome_table(T)
    S = FE.customer_stream(T, out)
    F = FE.offer_features(T, out, S)
    F["split"] = np.where(F.offer_time <= C.TRAIN_END, "train", "eval")
    Ltr = LB.labels_as_of(out, C.TRAIN_END)
    Lev = LB.labels_as_of(out, C.DATA_END)

    kappa, ktab = select_kappa(F, out)
    print("kappa", kappa, file=sys.stderr)
    ktab.to_csv(ART / "kappa_selection.csv", index=False)

    Ftr = F[F.split == "train"]
    Fev = F[F.split == "eval"]
    ev = Fev.merge(Lev, on="offer_id")
    cands = M.candidate_set(F, kappa)
    scores, pulses, fitted = {}, {}, {}
    for c in cands:
        c.fit(Ftr, Ltr)
        raw = c.score(ev)
        scores[c.name] = raw
        pulses[c.name] = c.to_pulse(raw)
        fitted[c.name] = c
        print("fitted", c.name, file=sys.stderr)

    # ---------- 제안 단위 평가
    res = {"kappa": kappa, "kappa_table": ktab.to_dict("records"), "kappa_v1": ktab.attrs["v1"]}
    b = ev.purchase_mature.eq(1).to_numpy()
    s = sincere_mask(ev)
    f = ev.faithful_mature.eq(1).to_numpy()
    g = ev.customer_id.to_numpy()
    res["auc_purchase"] = E.auc_ci(ev.y_purchase[b], {k: v[b] for k, v in scores.items()}, g[b]).to_dict("records")
    res["auc_sincere"] = E.auc_ci(1 - ev.y_bad[s], {k: v[s] for k, v in scores.items()}, g[s]).to_dict("records")
    res["auc_faithful"] = E.auc_ci(ev.y_faithful[f], {k: v[f] for k, v in scores.items()}, g[f]).to_dict("records")
    per = []
    for sec in ["insurance", "car", "ad"]:
        k = b & ev.sector.eq(sec).to_numpy()
        for n, v in scores.items():
            per.append({"sector": sec, "score": n, "auc": roc_auc_score(ev.y_purchase[k], v[k]), "n": int(k.sum()),
                        "pos": int(ev.y_purchase[k].sum())})
    res["auc_purchase_by_sector"] = per
    top = {}
    draws = {}
    for n, v in scores.items():
        r = E.top_vs_random(ev.y_purchase[b], v[b])
        lo, hi = E.top_rate_ci(ev.y_purchase[b], v[b], g[b])
        draws[n] = r.pop("rand_draws")
        top[n] = {**r, "top_lo": lo, "top_hi": hi}
    res["top10_purchase_offer"] = top
    # 십분위별 구매율 (리프트 곡선)
    dec = {}
    for n, v in scores.items():
        q = pd.qcut(pd.Series(v[b]).rank(method="first"), 10, labels=False)
        dec[n] = pd.Series(ev.y_purchase[b].to_numpy()).groupby(q.to_numpy()).mean().tolist()
    res["decile_purchase_rate"] = dec

    # ---------- 고객 단위 평가: 5/1 시점 점수 → 이후 확정된 제안의 실제 행동 (판매자가 DB를 사는 상황)
    evb = ev[b]  # 구매 라벨이 확정된 제안만 (분자와 분모 기준을 맞춤)
    evc = evb.groupby("customer_id").agg(n_offer=("offer_id", "size"), n_complete=("y_complete", "sum"),
                                         n_purchase=("y_purchase", "sum"), n_bad=("y_bad", "sum"),
                                         n_misc_early=("offer_id", lambda x: 0))
    ee = evb.merge(out[["offer_id", "misc_code"]], on="offer_id")
    evc["n_early_exit"] = ee.assign(e=ee.misc_code.eq("reward_only_early_exit")).groupby("customer_id").e.sum()
    evc["cherry_offers"] = evb.assign(c=(evb.y_complete == 1) & (evb.y_purchase == 0)
                                     ).groupby("customer_id").c.sum()
    evc["buyer"] = (evc.n_purchase > 0).astype(int)
    evc["cherry"] = ((evc.n_complete >= 2) & (evc.n_purchase == 0)).astype(int)
    evc["bad_any"] = (evc.n_bad > 0).astype(int)
    snap = SN.customer_snapshot(T, out, S, evc.index, EVAL_START)
    cust = {}
    snap_scores = {}
    for n, c in fitted.items():
        raw = c.score(snap)
        snap_scores[n] = raw
        y = evc.reindex(snap.customer_id)
        r = {}
        for col in ["buyer", "cherry", "bad_any"]:
            t_ = E.top_vs_random(y[col].to_numpy(), raw)
            t_.pop("rand_draws")
            r[col] = t_
        r["auc_buyer"] = roc_auc_score(y.buyer, raw)
        # 노출(받은 제안 수)을 보정한 비율: 상위 10% 고객의 제안당 구매·체리피킹·실패 비율 vs 전체
        topk = np.argsort(-raw, kind="mergesort")[: len(raw) // 10]
        yt = y.iloc[topk]
        r["per_offer_top10"] = {"purchase": float(yt.n_purchase.sum() / yt.n_offer.sum()),
                                "cherry": float(yt.cherry_offers.sum() / yt.n_offer.sum()),
                                "bad": float(yt.n_bad.sum() / yt.n_offer.sum()),
                                "complete": float(yt.n_complete.sum() / yt.n_offer.sum())}
        rng = np.random.default_rng(0)
        rr = []
        for _ in range(1000):
            ix = rng.choice(len(y), len(topk), replace=False); yr = y.iloc[ix]
            rr.append([yr.n_purchase.sum() / yr.n_offer.sum(), yr.cherry_offers.sum() / yr.n_offer.sum(),
                       yr.n_bad.sum() / yr.n_offer.sum()])
        rr = np.array(rr)
        r["per_offer_random"] = {k: {"mean": float(rr[:, i].mean()), "lo": float(np.quantile(rr[:, i], .025)),
                                     "hi": float(np.quantile(rr[:, i], .975))}
                                 for i, k in enumerate(["purchase", "cherry", "bad"])}
        r["mean_complete_top10"] = float(y.n_complete.to_numpy()[np.argsort(-raw)[: len(raw) // 10]].mean())
        cust[n] = r
    res["customer_level"] = cust
    res["customer_level_n"] = int(len(evc))
    res["customer_base_rates"] = evc[["buyer", "cherry", "bad_any"]].mean().to_dict()

    # ---------- 동적 반응 (1) 실제 로그: 연속한 두 제안 사이에 사건이 하나만 있었던 경우의 점수 변화
    DYN = ["P0_v1", "P2c_gbm_composite", "P6_gbm_monotone", "P7_signed_additive"]
    evs = ev.sort_values(["customer_id", "offer_ingest"]).copy()
    for n in DYN:
        evs[n] = pd.Series(pulses[n], index=ev.index).reindex(evs.index)
    cnt = ["h_n_noshow", "h_n_misconduct", "h_n_purchase", "h_n_complete_cs", "h_n_complete_ad", "h_n_srev_vhigh",
           "h_n_srev_low", "h_n_expire"]
    dd = evs.groupby("customer_id")[cnt + DYN].diff().dropna()
    dyn = {}
    for c_ in cnt:
        only = (dd[c_] > 0) & (dd[cnt].gt(0).sum(axis=1) == 1)
        dyn[c_] = {"n": int(only.sum()), **{n: (float(dd.loc[only, n].mean()) if only.any() else None) for n in DYN}}
    quiet = dd[cnt].eq(0).all(axis=1)
    dyn["no_event"] = {"n": int(quiet.sum()), **{n: float(dd.loc[quiet, n].mean()) for n in DYN}}
    res["dynamics_observed"] = dyn

    # ---------- 동적 반응 (2) 가상 실험: 같은 제안을 받았을 때 행동 X vs 기준 행동 (평가 제안 전체 평균)
    res["dynamics_whatif"] = whatif_table(ev, fitted, DYN[1:])

    # ---------- 주간 안정성: 주 단위 스냅샷 간 순위 상관
    weeks = pd.date_range("2026-05-04", "2026-06-29", freq="7D")
    custs = evc.index
    prev = None
    stab = []
    star = fitted["P6_gbm_monotone"]
    for w in weeks:
        sn = SN.customer_snapshot(T, out, S, custs, w)
        cur = pd.Series(star.to_pulse(star.score(sn)), index=custs)
        v1c = pd.Series(sn.pulse_v1.to_numpy(), index=custs)
        if prev is not None:
            stab.append({"week": str(w.date()), "spearman_star": spearmanr(prev[0], cur).statistic,
                         "spearman_v1": spearmanr(prev[1], v1c, nan_policy="omit").statistic})
        prev = (cur, v1c)
    res["weekly_stability"] = stab

    # ---------- 섹터 인지 버전(P5) 참고: 섹터를 넣으면 섹터 내 순위가 좋아지는가
    sec_m = M.Composite("P5_sector_aware", D.customer_feature_cols(F, False) + ["pulse_v1", "sector"], kappa)
    sec_m.fit(Ftr, Ltr)
    sv = sec_m.score(ev)
    res["p5_sector_aware"] = {"auc_all": roc_auc_score(ev.y_purchase[b], sv[b]),
                              "by_sector": {sec: roc_auc_score(ev.y_purchase[b & ev.sector.eq(sec).to_numpy()],
                                                               sv[b & ev.sector.eq(sec).to_numpy()])
                                            for sec in ["insurance", "car", "ad"]}}

    # 피처 중요도 (P★)
    imp = pd.Series(star.m_buy_.booster_.feature_importance("gain"), index=star.m_buy_.booster_.feature_name())
    impb = pd.Series(star.m_bad_.booster_.feature_importance("gain"), index=star.m_bad_.booster_.feature_name())
    res["importance_buy"] = (imp / imp.sum()).sort_values(ascending=False).head(15).to_dict()
    res["importance_bad"] = (impb / impb.sum()).sort_values(ascending=False).head(15).to_dict()

    import pickle
    with open(ART / "fitted.pkl", "wb") as fh:
        pickle.dump(fitted, fh)
    out_df = ev[["offer_id", "customer_id", "sector", "offer_time", "y_purchase", "purchase_mature",
                 "y_bad", "bad_mature", "y_accept", "y_faithful", "faithful_mature"]].copy()
    for n in scores:
        out_df[f"raw_{n}"] = scores[n]
        out_df[f"pulse_{n}"] = pulses[n]
    out_df.to_parquet(ART / "eval_scores.parquet", index=False)
    pd.DataFrame(draws).to_parquet(ART / "top10_random_draws.parquet", index=False)
    snap_df = pd.DataFrame({"customer_id": snap.customer_id, **{f"raw_{k}": v for k, v in snap_scores.items()}})
    snap_df.join(evc.reset_index(drop=True)).to_parquet(ART / "customer_snapshot_0501.parquet", index=False)
    (ART / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    import pickle
    with open(ART / "models.pkl", "wb") as fh:
        pickle.dump({"P_star": star, "kappa": kappa}, fh)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
