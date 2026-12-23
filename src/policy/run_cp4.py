"""CP4: 보상 정의, 오프폴리시 평가, 정책 후보 비교, 마진–DB 방향성 판정.

    python -m src.policy.run_cp4
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import pandas as pd

from ..etl import config as C, labels as LB
from ..pulse import score as PS
from . import data as PD, ope, policies as P

ART = C.ROOT / "artifacts" / "cp4"


def margin_y(d, scale=1.0):
    return 0.8 * scale * (d.charged - d.refunded) - d.reward_paid


def main():
    ART.mkdir(parents=True, exist_ok=True)
    T, out, S, F = PS.build_all()
    oot = pd.read_parquet(C.ROOT / "artifacts" / "pulse_oot.parquet")
    dtr = PD.build(T, F, LB.labels_as_of(out, C.TRAIN_END), oot)
    dtr = dtr[dtr.split == "train"].reset_index(drop=True)
    dtr["active14_mature"] = (dtr.offer_time + pd.Timedelta(days=15) <= C.TRAIN_END).astype(int)
    dev = PD.build(T, F, LB.labels_as_of(out, C.DATA_END), oot)
    dev = dev[dev.split == "eval"].reset_index(drop=True)
    print("train", len(dtr), "eval", len(dev), file=sys.stderr)

    om = P.OutcomeModel().fit(dtr)
    # 마진은 환불(제안 후 최대 19.6일)까지 끝난 뒤 확정: bad_mature(25일) 사용
    ytr = margin_y(dtr).to_numpy()
    cm = dtr.bad_mature.eq(1).to_numpy()
    tab_v1 = P.TablePolicy(P.key_v1, "table_v1").fit(dtr[cm], ytr[cm])
    tab_p = P.TablePolicy(P.key_pulse, "table_pulse").fit(dtr[cm], ytr[cm])
    ts_v1 = P.LinTS("v1").fit(dtr[cm], ytr[cm] / dtr.unit_price.to_numpy()[cm])
    ts_p = P.LinTS("pulse").fit(dtr[cm], ytr[cm] / dtr.unit_price.to_numpy()[cm])
    pols = {
        "B0 무작위(로깅)": P.uniform,
        "B1 항상 A": P.always("A"), "B1 항상 B": P.always("B"), "B1 항상 C": P.always("C"),
        "B2 칸별 최적 (섹터×v1그룹)": tab_v1,
        "B2' 칸별 최적 (섹터×Pulse구간)": tab_p,
        "B3 Thompson (v1그룹 맥락)": ts_v1,
        "B4 Thompson (Pulse 맥락)": ts_p,
        "B5 모델 기반 최적 (DM)": P.GreedyDM(om),
        "B5' 모델 기반 + 탐색 10%": P.GreedyDM(om, eps=0.1),
    }
    PI = {k: f(dev) for k, f in pols.items()}
    base = "B0 무작위(로깅)"
    res = {"n_train": len(dtr), "n_eval": len(dev)}

    def run(metric, y, mask, qhat):
        m = mask
        t = ope.boot_compare({k: v[m] for k, v in PI.items()}, base, dev.arm.to_numpy()[m],
                             dev.propensity.to_numpy()[m], y[m], qhat[m], dev.customer_id.to_numpy()[m])
        t["metric"] = metric
        return t

    tabs = [run("margin", margin_y(dev).to_numpy(), dev.bad_mature.eq(1).to_numpy(), om.q(dev, "margin")),
            run("purchase", dev.y_purchase.to_numpy().astype(float), dev.purchase_mature.eq(1).to_numpy(),
                om.q(dev, "purchase")),
            run("engage", dev.db_engage.to_numpy().astype(float), dev.faithful_mature.eq(1).to_numpy(),
                om.q(dev, "engage")),
            run("complete", dev.y_complete.to_numpy().astype(float), dev.complete_mature.eq(1).to_numpy(),
                om.q(dev, "complete")),
            run("active14", dev.active14.to_numpy().astype(float), dev.active14_mature.eq(1).to_numpy(),
                om.q(dev, "active14"))]
    R = pd.concat(tabs, ignore_index=True)
    R.to_csv(ART / "ope_results.csv", index=False)
    res["ope"] = R.to_dict("records")

    # 지급 리워드 (정책별 제안당 기대 지급액, DR)
    paid = dev.reward_paid.to_numpy()
    qpay = om.q(dev, "complete") * np.column_stack([dev[f"exp_reward_{a}"] for a in PD.ARMS])
    m = dev.complete_mature.eq(1).to_numpy()
    res["reward_paid"] = {k: ope.estimate(v[m], dev.arm.to_numpy()[m], dev.propensity.to_numpy()[m], paid[m],
                                          qpay[m])["DR"] for k, v in PI.items()}

    # 정책별 선택 분포 (Pulse 구간 × 섹터)
    grp = pd.cut(dev.pulse_star, [-1, 33, 66, 101], labels=["Pulse 하", "Pulse 중", "Pulse 상"]).astype(str)
    mix = {}
    for k, v in PI.items():
        dfm = pd.DataFrame(v, columns=PD.ARMS)
        dfm["g"] = (dev.sector.map({"insurance": "보험", "car": "자동차", "ad": "광고"}) + "·" + grp).values
        mix[k] = dfm.groupby("g")[PD.ARMS].mean().round(3).to_dict("index")
    res["arm_mix"] = mix
    # 로그의 실제 완료율 (Pulse 구간 × 배정 정책)
    res["complete_rate"] = dev[m].groupby([grp[m], "arm"]).y_complete.mean().unstack().to_dict("index")
    res["n_margin"] = int(dev.bad_mature.sum()); res["n_train_margin"] = int(cm.sum())

    # 완료 가치 가정 ±30%: 정책을 그 가정으로 다시 최적화하고 평가
    rob = []
    for sc in [0.7, 1.0, 1.3]:
        ysc = margin_y(dev, sc).to_numpy()
        q_sc = om.q(dev, "margin", price_scale=sc)
        g_sc = P.GreedyDM(om)
        g_sc.om = om
        pi_g = P.onehot(q_sc.argmax(1), len(dev))
        tab_sc = P.TablePolicy(P.key_pulse, "t").fit(dtr[cm], margin_y(dtr, sc).to_numpy()[cm])
        ts_sc = P.LinTS("pulse").fit(dtr[cm], margin_y(dtr, sc).to_numpy()[cm] / dtr.unit_price.to_numpy()[cm])
        cand = {"B0 무작위(로깅)": P.uniform(dev), "B1 항상 A": P.always("A")(dev), "B1 항상 C": P.always("C")(dev),
                "B2' 칸별 최적 (섹터×Pulse구간)": tab_sc(dev), "B4 Thompson (Pulse 맥락)": ts_sc(dev),
                "B5 모델 기반 최적 (DM)": pi_g}
        mm = dev.bad_mature.eq(1).to_numpy()
        for k, v in cand.items():
            e = ope.estimate(v[mm], dev.arm.to_numpy()[mm], dev.propensity.to_numpy()[mm], ysc[mm], q_sc[mm])
            rob.append({"scale": sc, "policy": k, **e})
    res["robustness"] = rob

    # Thompson Sampling 온라인 재생 평가 (평가 구간을 시간순으로 흘려보내며 학습)
    rp = {}
    order = dev[dev.bad_mature.eq(1)].sort_values("offer_ingest")
    ym = margin_y(order).to_numpy()
    for name, feats in [("B3 Thompson (v1그룹 맥락)", "v1"), ("B4 Thompson (Pulse 맥락)", "pulse")]:
        ts = P.LinTS(feats).fit(dtr[cm], ytr[cm] / dtr.unit_price.to_numpy()[cm])
        got = ts.replay(order, ym / order.unit_price.to_numpy(), ym)
        rp[name] = {"n_matched": int(len(got)), "mean_margin": float(got.mean()),
                    "se": float(got.std() / np.sqrt(len(got)))}
    rp["B0 무작위(로깅)"] = {"n_matched": int(len(order)), "mean_margin": float(ym.mean()),
                          "se": float(ym.std() / np.sqrt(len(ym)))}
    res["replay"] = rp

    (ART / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    with open(ART / "policies.pkl", "wb") as fh:
        pickle.dump({"outcome_model": om, "table_pulse": tab_p, "table_v1": tab_v1, "ts_pulse": ts_p, "ts_v1": ts_v1},
                    fh)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
