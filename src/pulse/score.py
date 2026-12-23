"""최종 Pulse(P★) 사용 함수.

- fit_final(): 학습 구간(~4/30) 데이터로 P★ 학습 → artifacts/pulse_star.pkl
- out_of_time_scores(): 월마다 '그 달 이전 데이터로만 학습한 P★'로 그 달 제안의 Pulse 계산
  (Track 2 정책 학습·평가용. 같은 데이터로 학습하고 점수 매기는 누수를 막음)
- score_pulse(customer_ids, as_of): 임의 시각의 Pulse + 구성요소 + 점수를 움직인 주요 요인 (데모용)
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from ..etl import clean, config as C, features as FE, labels as LB
from . import data as D, models as M, snapshot as SN


def selected_kappa() -> float:
    """CP2에서 고른 κ."""
    return json.loads((C.ROOT / "artifacts" / "cp2" / "results.json").read_text())["kappa"]


def star_model(F, kappa=None):
    kappa = selected_kappa() if kappa is None else kappa
    cols = [c for c in D.customer_feature_cols(F, sensitive=False) if c not in M.POLICY_DEPENDENT + M.REDUNDANT]
    return M.Composite("P_star", cols + ["pulse_v1"], kappa, monotone=True)


def build_all():
    ev, _ = clean.load_events()
    T = clean.build_tables(ev)
    out = LB.outcome_table(T)
    S = FE.customer_stream(T, out)
    F = FE.offer_features(T, out, S)
    return T, out, S, F


# 2월은 제외: 1/31 시점에는 구매 라벨(30일)이 확정된 상담 제안이 없어 모델을 학습할 수 없음
def out_of_time_scores(F, out, months=("2026-03", "2026-04", "2026-05", "2026-06", "2026-07")):
    rows = []
    for m in months:
        start = pd.Timestamp(m + "-01")
        end = start + pd.offsets.MonthBegin(1)
        Ftr = F[F.offer_time < start]
        Ltr = LB.labels_as_of(out, start - pd.Timedelta(seconds=1))
        mdl = star_model(F).fit(Ftr, Ltr)
        Fm = F[(F.offer_time >= start) & (F.offer_time < end)]
        pb, pdd = mdl.components(Fm)
        raw = mdl.score(Fm)
        rows.append(pd.DataFrame({"offer_id": Fm.offer_id.values, "pulse_star": mdl.to_pulse(raw),
                                  "p_buy": pb, "p_bad": pdd, "model_month": m}))
    return pd.concat(rows, ignore_index=True)


def score_pulse(customer_ids, as_of, model, T, out, S, top_k=3):
    snap = SN.customer_snapshot(T, out, S, customer_ids, as_of)
    pb, pdd = model.components(snap)
    raw = model.score(snap)
    X = model._X(snap)
    contrib = model.m_buy_.booster_.predict(X, pred_contrib=True)[:, :-1]
    names = list(X.columns)
    drivers = []
    for row in contrib:
        idx = np.argsort(-np.abs(row))[:top_k]
        drivers.append([(names[i], float(row[i])) for i in idx])
    return pd.DataFrame({"customer_id": snap.customer_id, "as_of": pd.Timestamp(as_of),
                         "pulse": np.round(model.to_pulse(raw), 1), "p_purchase": pb, "p_bad_given_accept": pdd,
                         "top_drivers": drivers})


def main():
    T, out, S, F = build_all()
    Ltr = LB.labels_as_of(out, C.TRAIN_END)
    final = star_model(F).fit(F[F.offer_time <= C.TRAIN_END], Ltr)
    (C.ROOT / "artifacts").mkdir(exist_ok=True)
    with open(C.ROOT / "artifacts" / "pulse_star.pkl", "wb") as fh:
        pickle.dump(final, fh)
    oot = out_of_time_scores(F, out)
    oot.to_parquet(C.ROOT / "artifacts" / "pulse_oot.parquet", index=False)
    demo = score_pulse(out.customer_id.unique()[:5], C.DATA_END, final, T, out, S)
    print(demo.to_string())
    print(oot.groupby("model_month").pulse_star.describe().round(1))


if __name__ == "__main__":
    main()
