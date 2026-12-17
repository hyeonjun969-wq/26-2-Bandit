"""CP5: 시뮬레이터로 정책 비교 (5개 고객 집단 × 6회차).

    python -m src.sim.run_cp5
"""
from __future__ import annotations

import copy
import json
import pickle
import sys

import numpy as np
import pandas as pd

from ..etl import config as C, labels as LB
from ..pulse import score as PS
from ..policy import data as PD, policies as P
from .simulator import Environment, simulate

ART = C.ROOT / "artifacts" / "cp5"
SEEDS = [11, 22, 33, 44, 55]


def main():
    ART.mkdir(parents=True, exist_ok=True)
    T, out, S, F = PS.build_all()
    star = pickle.load(open(C.ROOT / "artifacts" / "pulse_star.pkl", "rb"))
    pol = pickle.load(open(C.ROOT / "artifacts" / "cp4" / "policies.pkl", "rb"))
    L = LB.labels_as_of(out, C.DATA_END)
    d = F.merge(L, on="offer_id").merge(out[["offer_id", "srev_stars"]], on="offer_id")
    d = d.rename(columns={"srev_rel_stars": "srev_rel"})
    d["list_fee"] = T["offers"].set_index("offer_id").base_reward.reindex(d.offer_id).to_numpy() * 10
    state_cols = list(star.cols)
    num_cols = [c for c in state_cols if pd.api.types.is_numeric_dtype(d[c])]
    env = Environment(num_cols).fit(d)
    print("env fitted", file=sys.stderr)

    ev = d[d.offer_time > C.TRAIN_END]
    pop = ev.sort_values("offer_ingest").groupby("customer_id").head(1)
    from ..pulse import data as D
    keep = list(dict.fromkeys(state_cols + D.customer_feature_cols(F, True) + [c for c in P.CTX if c in d.columns
                              and c not in ("pulse_star", "p_buy", "p_bad", "unit_price", "list_fee", "hour")]))
    pop = pop[keep].reset_index(drop=True)
    cond = ev[["sector", "list_fee", "fee_multiplier"]].copy()
    cond["unit_price"] = cond.list_fee * cond.fee_multiplier

    om = pol["outcome_model"]
    v1_rule = lambda dd: P.onehot(np.select([dd.pulse_group_v1.eq("high"), dd.pulse_group_v1.eq("mid")], [0, 1], 2),
                                  len(dd))  # noqa: E731
    pols = {
        "B0 무작위(로깅)": (P.uniform, None),
        "B1 항상 A": (P.always("A"), None),
        "B1 항상 C": (P.always("C"), None),
        "B6 v1식 (상위 그룹일수록 후하게)": (v1_rule, None),
        "B2' 칸별 최적 (섹터×Pulse구간)": (pol["table_pulse"], None),
        "B5 모델 기반 최적 (DM)": (P.GreedyDM(om), None),
        "B4 Thompson (Pulse 맥락, 고정)": (pol["ts_pulse"], None),
        "B4+ Thompson (Pulse 맥락, 온라인 학습)": ("online", None),
    }
    rows, rounds_rows = [], []
    for name, (f, _) in pols.items():
        for sd in SEEDS:
            learner = None
            if f == "online":
                learner = copy.deepcopy(pol["ts_pulse"]); learner.n_mc = 100
                learner.seed = sd
                fn = learner
            else:
                fn = f
            Lg, db = simulate(fn, env, star, pop, cond, rounds=6, n=5000, seed=sd, learner=learner)
            rows.append({"policy": name, "seed": sd, "margin_per_offer": Lg.margin.mean(),
                         "purchase_per_offer": Lg.purchase.mean(), "complete": Lg.complete.mean(),
                         "bad_per_offer": (Lg.noshow | Lg.misconduct).mean(), "reward_per_offer": Lg.reward.mean(),
                         "share_A": (Lg.arm == "A").mean(), "share_C": (Lg.arm == "C").mean(), **db})
            g = Lg.groupby("round").agg(margin=("margin", "mean"), purchase=("purchase", "mean"))
            for rr, v in g.iterrows():
                rounds_rows.append({"policy": name, "seed": sd, "round": int(rr), **v.to_dict()})
        print("simulated", name, file=sys.stderr)
    R = pd.DataFrame(rows)
    R.to_csv(ART / "sim_runs.csv", index=False)
    pd.DataFrame(rounds_rows).to_csv(ART / "sim_rounds.csv", index=False)
    # 같은 seed끼리 짝지어 무작위 대비 차이
    base = R[R.policy == "B0 무작위(로깅)"].set_index("seed")
    summ = []
    for name, g in R.groupby("policy", sort=False):
        g = g.set_index("seed")
        r = {"policy": name}
        for m in ["margin_per_offer", "purchase_per_offer", "bad_per_offer", "reward_per_offer", "complete",
                  "db_value_top20", "db_precision_top20", "share_A", "share_C"]:
            diff = g[m] - base[m]
            r[m] = g[m].mean(); r[m + "_sd"] = g[m].std()
            r[m + "_diff"] = diff.mean(); r[m + "_diff_se"] = diff.std() / np.sqrt(len(diff))
        summ.append(r)
    (ART / "results.json").write_text(json.dumps({"summary": summ, "seeds": SEEDS, "rounds": 6, "n": 5000},
                                                 ensure_ascii=False, indent=1, default=float))
    print(pd.DataFrame(summ)[["policy", "margin_per_offer", "margin_per_offer_diff", "margin_per_offer_diff_se",
                              "purchase_per_offer_diff", "db_value_top20", "db_value_top20_diff",
                              "db_value_top20_diff_se", "bad_per_offer_diff", "share_A"]].round(4).to_string())


if __name__ == "__main__":
    main()
