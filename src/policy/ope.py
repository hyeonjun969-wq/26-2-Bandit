"""오프폴리시 평가: IPS, SNIPS, DR. 로깅 확률은 기록된 arm_probability(=1/3) 사용.

정책 π는 (n × 3) 확률 행렬. 결과 y, 로깅 arm, 로깅 확률 μ, 보상 모델 q̂(x,a) (n × 3).
  IPS   = mean( π(a_i|x_i)/μ_i · y_i )
  SNIPS = Σ w_i y_i / Σ w_i
  DR    = mean( Σ_a π(a|x_i) q̂(x_i,a) + π(a_i|x_i)/μ_i · (y_i − q̂(x_i,a_i)) )
CI: 고객 단위 클러스터 부트스트랩. 정책 간 차이는 같은 부트스트랩 표본에서 짝지어 계산.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ARM_IDX = {"A": 0, "B": 1, "C": 2}


def _terms(pi, arm, mu, y, qhat):
    a = np.array([ARM_IDX[x] for x in arm])
    n = len(y)
    pa = pi[np.arange(n), a]
    w = pa / mu
    ips = w * y
    dr = (pi * qhat).sum(1) + w * (y - qhat[np.arange(n), a])
    return w, ips, dr


def estimate(pi, arm, mu, y, qhat):
    w, ips, dr = _terms(pi, arm, mu, y, qhat)
    return {"IPS": ips.mean(), "SNIPS": (w * y).sum() / w.sum(), "DR": dr.mean()}


def boot_compare(policies: dict, base: str, arm, mu, y, qhat, groups, n_boot=300, seed=0):
    """정책별 DR·SNIPS·IPS 추정치와 CI, 기준 정책 대비 차이의 CI."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    ends = np.r_[starts[1:], len(order)]
    T = {}
    for k, pi in policies.items():
        w, ips, dr = _terms(pi, arm, mu, y, qhat)
        T[k] = (w, w * y, dr)
    point = {k: {"DR": T[k][2].mean(), "SNIPS": T[k][1].sum() / T[k][0].sum(), "IPS": T[k][1].mean()} for k in T}
    bs = {k: {"DR": [], "SNIPS": [], "IPS": []} for k in T}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[p]:ends[p]] for p in pick])
        for k, (w, wy, dr) in T.items():
            bs[k]["DR"].append(dr[idx].mean())
            bs[k]["IPS"].append(wy[idx].mean())
            bs[k]["SNIPS"].append(wy[idx].sum() / w[idx].sum())
    rows = []
    for k in T:
        r = {"policy": k}
        for m in ["DR", "SNIPS", "IPS"]:
            b = np.array(bs[k][m]); bb = np.array(bs[base][m])
            r[m] = point[k][m]; r[f"{m}_lo"] = np.quantile(b, .025); r[f"{m}_hi"] = np.quantile(b, .975)
            r[f"{m}_diff"] = point[k][m] - point[base][m]
            r[f"{m}_diff_lo"] = np.quantile(b - bb, .025); r[f"{m}_diff_hi"] = np.quantile(b - bb, .975)
        rows.append(r)
    return pd.DataFrame(rows)
