"""정책 후보. 모든 정책은 (맥락 DataFrame) → (n × 3) A/B/C 확률 행렬."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from .data import ARMS

CTX = ["pulse_star", "p_buy", "p_bad", "r_accept", "r_complete", "days_since_session", "w30d_n_active_day",
       "h_n_offer", "mean_resp_min", "w30d_scr_rewards", "cs_tenure_days", "cs_is_backfill", "hour",
       "unit_price", "list_fee", "pulse_v1"]


def _ctx(d):
    X = d[CTX].astype(float).copy()
    for s in ["insurance", "car", "ad"]:
        X[f"sec_{s}"] = (d.sector == s).astype(float)
    for g in ["high", "mid", "low"]:
        X[f"v1_{g}"] = (d.pulse_group_v1 == g).astype(float)
    return X


def onehot(idx, n):
    P = np.zeros((n, 3)); P[np.arange(n), idx] = 1; return P


# ---------------------------------------------------------------- 결과 모델 (DM, DR의 q̂)
class OutcomeModel:
    """arm을 입력으로 넣은 GBM으로 완료·환불·구매·참여·접속일을 예측.
    마진 q̂(x,a) = P(완료|x,a) · [0.8·단가·(1 − P(환불|완료)) − 기대보상(a)]  (기대보상은 운영 규칙에서 계산)"""

    def __init__(self, seed=0):
        self.seed = seed

    def _X(self, d, arm):
        X = _ctx(d)
        for a in ARMS:
            X[f"arm_{a}"] = float(arm == a) if isinstance(arm, str) else (d.arm == a).astype(float).to_numpy()
        return X

    def _m(self, obj="binary"):
        return lgb.LGBMRegressor(objective=obj, n_estimators=300, learning_rate=0.04, num_leaves=15,
                                 min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 reg_lambda=5, random_state=self.seed, verbose=-1)

    def fit(self, d):
        X = self._X(d, None)
        cm = d.complete_mature.eq(1)
        self.comp_ = self._m("binary").fit(X[cm], d.y_complete[cm])
        cc = cm & d.y_complete.eq(1) & d.bad_mature.eq(1)
        self.refund_rate_ = d.loc[cc].groupby("sector").apply(lambda g: (g.refunded > 0).mean()).to_dict()
        pm = d.purchase_mature.eq(1)
        self.buy_ = self._m("binary").fit(X[pm], d.y_purchase[pm])
        fm = d.faithful_mature.eq(1)
        self.eng_ = self._m("binary").fit(X[fm], d.db_engage[fm])
        am = d.active14_mature.eq(1)
        self.act_ = self._m("regression").fit(X[am], d.active14[am])
        return self

    def q(self, d, what="margin", price_scale=1.0):
        out = np.zeros((len(d), 3))
        rr = d.sector.map(self.refund_rate_).fillna(0).to_numpy()
        for j, a in enumerate(ARMS):
            X = self._X(d, a)
            if what == "margin":
                pc = self.comp_.predict(X)
                out[:, j] = pc * (0.8 * price_scale * d.unit_price.to_numpy() * (1 - rr) - d[f"exp_reward_{a}"].to_numpy())
            elif what == "complete":
                out[:, j] = self.comp_.predict(X)
            elif what == "purchase":
                out[:, j] = self.buy_.predict(X)
            elif what == "engage":
                out[:, j] = self.eng_.predict(X)
            elif what == "active14":
                out[:, j] = self.act_.predict(X)
        return out


# ---------------------------------------------------------------- 단순 정책
def uniform(d):
    return np.full((len(d), 3), 1 / 3)


def always(arm):
    return lambda d: onehot(np.full(len(d), ARMS.index(arm)), len(d))


class TablePolicy:
    """칸(섹터 × 그룹)별로 학습 구간 평균 마진이 가장 큰 정책을 고정 배정."""

    def __init__(self, group_fn, name):
        self.group_fn, self.name = group_fn, name

    def fit(self, d, y):
        k = self.group_fn(d)
        t = pd.DataFrame({"k": k, "arm": d.arm, "y": y}).groupby(["k", "arm"]).y.mean().unstack()
        self.best_ = t.idxmax(axis=1).to_dict()
        return self

    def __call__(self, d):
        k = self.group_fn(d)
        return onehot(np.array([ARMS.index(self.best_.get(x, "A")) for x in k]), len(d))


def key_v1(d):
    return (d.sector + "|" + d.pulse_group_v1.astype(str)).to_numpy()


def key_pulse(d):
    t = pd.cut(d.pulse_star, [-1, 33, 66, 101], labels=["low", "mid", "high"]).astype(str)
    return (d.sector + "|" + t).to_numpy()


class GreedyDM:
    """결과 모델이 예측한 기대 마진이 가장 큰 정책. eps만큼 나머지 정책에 확률을 남김(탐색·안전)."""

    def __init__(self, om, eps=0.0, what="margin", lam=0.0, db="engage", db_value=None):
        self.om, self.eps, self.what, self.lam, self.db, self.db_value = om, eps, what, lam, db, db_value

    def __call__(self, d):
        q = self.om.q(d, "margin")
        if self.lam:
            q = q + self.lam * self.db_value(d)[:, None] * self.om.q(d, self.db)
        P = onehot(q.argmax(1), len(d))
        return (1 - self.eps) * P + self.eps / 3


# ---------------------------------------------------------------- Thompson Sampling (선형 가우시안, 정책별 사후분포)
class LinTS:
    """정책 a마다 보상 y/단가 ~ N(φ(x)ᵀθ_a, σ²), θ_a ~ N(0, σ²/λ I).
    선택 확률 π(a|x) = P(θ 표본에서 a가 최대) 를 몬테카를로로 계산."""

    def __init__(self, feats="pulse", lam=5.0, n_mc=300, seed=0):
        self.feats, self.lam, self.n_mc, self.seed = feats, lam, n_mc, seed

    def phi(self, d):
        cols = {"bias": np.ones(len(d))}
        for s in ["insurance", "car", "ad"]:
            cols[f"sec_{s}"] = (d.sector == s).astype(float).to_numpy()
        for g in ["high", "mid", "low"]:
            for s in ["insurance", "car", "ad"]:
                cols[f"{s}_{g}"] = ((d.pulse_group_v1 == g) & (d.sector == s)).astype(float).to_numpy()
        if self.feats == "pulse":
            z = (d.pulse_star.to_numpy() - 50) / 30
            for s in ["insurance", "car", "ad"]:
                m = (d.sector == s).to_numpy().astype(float)
                cols[f"{s}_pulse"] = m * z
                cols[f"{s}_pulse2"] = m * z ** 2
                cols[f"{s}_pbuy"] = m * (np.log(d.p_buy.to_numpy()) + 4)
                cols[f"{s}_pbad"] = m * (np.log(d.p_bad.to_numpy()) + 3)
                cols[f"{s}_racc"] = m * (d.r_accept.to_numpy() - 0.43) * 3
        return np.column_stack(list(cols.values()))

    def init(self, k):
        self.A_ = [self.lam * np.eye(k) for _ in ARMS]
        self.b_ = [np.zeros(k) for _ in ARMS]
        self.s2_ = [1.0 for _ in ARMS]

    def update(self, Phi, arms, y):
        for j, a in enumerate(ARMS):
            m = arms == a
            self.A_[j] += Phi[m].T @ Phi[m]
            self.b_[j] += Phi[m].T @ y[m]

    def fit(self, d, y_norm):
        Phi = self.phi(d)
        self.init(Phi.shape[1])
        self.update(Phi, d.arm.to_numpy(), y_norm)
        for j, a in enumerate(ARMS):
            m = d.arm.to_numpy() == a
            th = np.linalg.solve(self.A_[j], self.b_[j])
            self.s2_[j] = float(np.var(y_norm[m] - Phi[m] @ th))
        return self

    def _post(self, j):
        cov = self.s2_[j] * np.linalg.inv(self.A_[j])
        return np.linalg.solve(self.A_[j], self.b_[j]), cov

    def probs(self, d, rng=None):
        rng = rng or np.random.default_rng(self.seed)
        Phi = self.phi(d)
        wins = np.zeros((len(d), 3))
        draws = []
        for j in range(3):
            mu, cov = self._post(j)
            th = rng.multivariate_normal(mu, cov, self.n_mc)        # (n_mc, k)
            draws.append(Phi @ th.T)                               # (n, n_mc)
        V = np.stack(draws, axis=2)                                # (n, n_mc, 3)
        best = V.argmax(2)
        for j in range(3):
            wins[:, j] = (best == j).mean(1)
        return wins

    def __call__(self, d):
        return self.probs(d)

    def replay(self, d, y_norm, y_report, rng=None):
        """기록 재생(replay) 온라인 평가: 시간순으로 TS가 고른 정책이 실제 배정과 같을 때만 결과를 받고 갱신.
        로깅이 균등 무작위이므로 이 평균은 정책을 온라인으로 운영했을 때 가치의 불편 추정."""
        rng = rng or np.random.default_rng(self.seed + 1)
        Phi = self.phi(d)
        arms = d.arm.to_numpy()
        got = []
        for i in range(len(d)):
            sc = []
            for j in range(3):
                mu, cov = self._post(j)
                L_ = np.linalg.cholesky(cov + 1e-12 * np.eye(len(mu)))
                th = mu + L_ @ rng.standard_normal(len(mu))
                sc.append(Phi[i] @ th)
            a = ARMS[int(np.argmax(sc))]
            if a == arms[i]:
                got.append(y_report[i])
                j = ARMS.index(a)
                self.A_[j] += np.outer(Phi[i], Phi[i]); self.b_[j] += Phi[i] * y_norm[i]
        return np.array(got)
