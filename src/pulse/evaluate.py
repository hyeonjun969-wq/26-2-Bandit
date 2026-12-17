"""Pulse 평가: AUC(고객 단위 클러스터 부트스트랩 CI), 상위 10% vs 무작위 추출, 체리피커 비중."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _cluster_boot_idx(groups: np.ndarray, n_boot: int, rng) -> list[np.ndarray]:
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [[] for _ in range(len(uniq))]
    for i, g in enumerate(inv):
        members[g].append(i)
    members = [np.array(m) for m in members]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[p] for p in pick]))
    return out


def auc_ci(y, scores: dict, groups, n_boot=300, seed=0) -> pd.DataFrame:
    """여러 점수의 AUC와 95% CI, 그리고 기준(첫 번째 점수) 대비 차이의 CI (같은 부트스트랩 표본으로 짝지어 계산)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = _cluster_boot_idx(np.asarray(groups), n_boot, rng)
    names = list(scores)
    S = {k: np.asarray(v, float) for k, v in scores.items()}
    point = {k: roc_auc_score(y, S[k]) for k in names}
    boots = {k: [] for k in names}
    for ix in idx:
        yy = y[ix]
        if yy.min() == yy.max():
            continue
        for k in names:
            boots[k].append(roc_auc_score(yy, S[k][ix]))
    base = names[0]
    rows = []
    for k in names:
        b = np.array(boots[k]); d = b - np.array(boots[base])
        rows.append({"score": k, "auc": point[k], "lo": np.quantile(b, .025), "hi": np.quantile(b, .975),
                     "diff_vs_base": point[k] - point[base], "diff_lo": np.quantile(d, .025),
                     "diff_hi": np.quantile(d, .975)})
    return pd.DataFrame(rows)


def top_vs_random(y, score, frac=0.10, n_draw=1000, seed=0) -> dict:
    """점수 상위 frac와 같은 수를 무작위로 n_draw번 뽑았을 때의 실제 발생률 비교."""
    y = np.asarray(y, float); s = np.asarray(score, float)
    k = max(1, int(round(len(y) * frac)))
    top = np.argsort(-s, kind="mergesort")[:k]
    top_rate = y[top].mean()
    rng = np.random.default_rng(seed)
    rand = np.array([y[rng.choice(len(y), k, replace=False)].mean() for _ in range(n_draw)])
    return {"k": k, "top_rate": top_rate, "rand_mean": rand.mean(), "rand_lo": np.quantile(rand, .025),
            "rand_hi": np.quantile(rand, .975), "lift": top_rate / rand.mean(),
            "p_value": (np.sum(rand >= top_rate) + 1) / (n_draw + 1), "rand_draws": rand}


def top_rate_ci(y, score, groups, frac=0.10, n_boot=300, seed=0):
    """상위 frac 발생률의 부트스트랩 CI (고객 클러스터)."""
    y = np.asarray(y, float); s = np.asarray(score, float)
    rng = np.random.default_rng(seed)
    vals = []
    for ix in _cluster_boot_idx(np.asarray(groups), n_boot, rng):
        k = max(1, int(round(len(ix) * frac)))
        top = ix[np.argsort(-s[ix], kind="mergesort")[:k]]
        vals.append(y[top].mean())
    return np.quantile(vals, .025), np.quantile(vals, .975)
