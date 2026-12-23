"""Pulse 후보 모델.

공통 인터페이스
    m = Candidate(...).fit(train_features, train_labels)   # 학습 라벨은 학습 컷오프 시점 기준
    raw = m.score(features)                                  # 클수록 가치 있는 고객
    pulse = m.to_pulse(raw)                                  # 0~100 (학습 구간 분포의 백분위)

최종 후보(P★)의 원점수
    raw = log P(구매) + κ · log(1 − P(불성실 | 상담 수락))
  - P(구매): 제안 1건이 정해진 기간(30일, 광고 14일) 안의 구매로 이어질 확률 (고객 단위 피처만 사용, 섹터·리워드 미사용)
  - P(불성실 | 수락): 상담을 수락한 뒤 노쇼·당일취소·불성실 판정이 날 확률
  - κ: 내부 검증(1~2월 학습 → 3월 검증)에서 고른 성실성 가중치
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from . import data as D


def _gbm(seed=0, mono=None):
    kw = {} if mono is None else {"monotone_constraints": mono, "monotone_constraints_method": "advanced"}
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                              random_state=seed, verbose=-1, **kw)


# 정책(리워드 금액·배정)에 따라 달라지는 피처: Pulse가 정책에 끌려가지 않도록 최종 후보에서 제외
POLICY_DEPENDENT = ["h_offered_reward", "h_reward_paid_sum", "h_n_offer_A", "h_n_offer_C", "h_n_complete_A",
                    "h_n_complete_C", "w7d_n_offer_A", "w7d_n_offer_C", "w7d_n_complete_A", "w7d_n_complete_C",
                    "w30d_n_offer_A", "w30d_n_offer_C", "w30d_n_complete_A", "w30d_n_complete_C",
                    "r_complete_A", "r_complete_C", "reward_sensitivity"]

# 부호를 고정한 피처와 겹치는 합계·비율 (남겨 두면 제약을 우회하므로 P6에서 제외)
REDUNDANT = ["h_n_complete", "w7d_n_complete", "w30d_n_complete", "r_complete", "h_n_srev", "h_n_purchase",
             "w7d_n_purchase", "w30d_n_purchase", "r_bad", "h_n_resp", "h_n_resp60", "w7d_n_resp", "w30d_n_resp",
             "w7d_n_resp60", "w30d_n_resp60", "h_resp_min_sum", "h_crev_stars_sum", "h_n_crev",
             # 완료·구매 직후 0으로 돌아가 좋은 사건이 점수를 내리게 만드는 피처
             "days_since_complete", "days_since_purchase"]

# 행동 → 점수 방향 고정 (+1: 늘면 Pulse 상승, −1: 늘면 하락). 구매 모델 기준이며 불성실 모델은 부호를 뒤집는다.
MONOTONE = {
    **{c: +1 for c in ["h_n_purchase", "h_n_purchase_cs", "h_n_purchase_ad", "w7d_n_purchase", "w30d_n_purchase",
                       "w7d_n_purchase_cs", "w30d_n_purchase_cs", "w7d_n_purchase_ad", "w30d_n_purchase_ad",
                       "h_purchase_amount_sum", "r_purchase_per_complete", "h_n_srev_high", "h_n_srev_vhigh",
                       "h_srev_rel_sum", "h_n_complete_cs", "w7d_n_complete_cs", "w30d_n_complete_cs",
                       "h_n_resp10", "r_resp10", "mean_srev_rel", "pulse_v1", "h_n_accept_cs", "r_accept",
                       "w7d_n_resp10", "w30d_n_resp10"]},
    **{c: -1 for c in ["h_n_noshow", "h_n_sameday_cancel", "h_n_misconduct", "h_n_misc_early_exit",
                       "h_n_misc_false_info", "h_n_misc_ad_abuse", "w7d_n_noshow", "w30d_n_noshow",
                       "w7d_n_misconduct", "w30d_n_misconduct", "h_n_srev_low", "w7d_n_srev_low",
                       "w30d_n_srev_low", "h_n_expire", "w7d_n_expire", "w30d_n_expire", "r_expire", "r_bad",
                       "h_n_flagged", "days_since_session", "mean_resp_min"]},
}


def _lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=3000))


def _log(p):
    return np.log(np.clip(p, 1e-6, 1 - 1e-6))


class _Base:
    name = "base"

    def to_pulse(self, raw):
        """학습 구간 원점수 분포의 백분위 × 100 (0~100). 기준 분포는 학습 시 고정."""
        return 100 * np.searchsorted(self.ref_, raw, side="right") / len(self.ref_)

    def _set_ref(self, Ftr):
        self.ref_ = np.sort(self.score(Ftr))
        return self


class V1(_Base):
    """운영 v1 (기준선): 제안 시점에 기록된 v1 점수 그대로."""
    name = "P0_v1"

    def fit(self, Ftr, Ltr):
        return self._set_ref(Ftr)

    def score(self, F):
        return F["pulse_v1"].fillna(50.0).to_numpy(float)  # 관측 전이면 운영 기본값 50

    def to_pulse(self, raw):
        return np.asarray(raw, float)


class Composite(_Base):
    """P(구매)와 P(불성실|수락)을 학습해 결합. model='gbm'|'lr', cols로 피처 선택."""

    def __init__(self, name, cols, kappa=5.0, model="gbm", weight=None, seed=0, monotone=False):
        self.name, self.cols, self.kappa, self.model, self.weight, self.seed = name, cols, kappa, model, weight, seed
        self.monotone = monotone

    def _new(self, sign=+1):
        if self.model != "gbm":
            return _lr()
        mono = [sign * MONOTONE.get(c, 0) for c in self.cols] if self.monotone else None
        return _gbm(self.seed, mono)

    def _X(self, F):
        X, _ = D.design(F, self.cols, self.cats_)
        if self.model == "lr":
            X = X.select_dtypes("number")
        return X

    def fit(self, Ftr, Ltr):
        d = Ftr.merge(Ltr, on="offer_id")
        _, self.cats_ = D.design(d, self.cols)
        X = self._X(d)
        a = d.purchase_mature.eq(1).to_numpy()
        w = None if self.weight is None else self.weight(d)[a]
        self.m_buy_ = self._new()
        if w is None:
            self.m_buy_.fit(X[a], d.y_purchase[a])
        else:
            self.m_buy_.fit(X[a], d.y_purchase[a], **({"sample_weight": w} if self.model == "gbm"
                                                       else {"logisticregression__sample_weight": w}))
        b = (d.bad_mature.eq(1) & d.y_accept.eq(1) & d.sector.ne("ad")).to_numpy()
        self.m_bad_ = self._new(sign=-1).fit(X[b], d.y_bad[b])
        return self._set_ref(Ftr)

    def components(self, F):
        X = self._X(F)
        return self.m_buy_.predict_proba(X)[:, 1], self.m_bad_.predict_proba(X)[:, 1]

    def score(self, F):
        pb, pd_ = self.components(F)
        return _log(pb) + self.kappa * _log(1 - pd_)


class BayesDynamic(_Base):
    """P3: 가입 정보로 만든 초기값(사전)에서 행동 로그로 갱신되는 베이지안 점수.
    구매율 사후평균 = (k·p0 + 구매 수) / (k + 제안 수), 불성실률 사후평균 = (k·q0 + 실패 수) / (k + 상담 수락 수)."""
    name = "P3_bayes"

    def __init__(self, static_cols, k=3.0, kappa=5.0):
        self.static_cols, self.k, self.kappa = static_cols, k, kappa

    def fit(self, Ftr, Ltr):
        self.prior_ = Composite("prior", self.static_cols, kappa=self.kappa).fit(Ftr, Ltr)
        return self._set_ref(Ftr)

    def score(self, F):
        p0, q0 = self.prior_.components(F)
        k = self.k
        pb = (k * p0 + F.h_n_purchase) / (k + F.h_n_offer)
        bad = F.h_n_noshow + F.h_n_sameday_cancel + F.h_n_misconduct
        qb = (k * q0 + bad) / (k + F.h_n_accept_cs)
        return (_log(pb) + self.kappa * _log(1 - qb)).to_numpy(float)


def ipcw(d):
    """미확정 라벨 보정 가중치: 확정 건에 1 / P(확정 | 섹터, 월)."""
    mon = d.offer_time.dt.month
    pm = d.groupby([d.sector, mon]).purchase_mature.transform("mean")
    return (1 / pm).to_numpy()


def candidate_set(F: pd.DataFrame, kappa: float = 5.0) -> list:
    nos = D.customer_feature_cols(F, sensitive=False)
    sen = D.customer_feature_cols(F, sensitive=True)
    static = [c for c in nos if c.startswith(("cs_", "cat_"))]
    v1_events = ["h_n_complete", "h_n_srev_high", "h_n_srev_vhigh", "h_n_srev_low", "h_n_purchase_cs",
                 "h_n_purchase_ad", "h_n_noshow", "h_n_sameday_cancel", "h_n_misconduct", "h_n_complete_ad",
                 "h_n_resp10", "h_n_resp60", "h_n_expire", "w7d_n_active_day", "w7d_dur_sum",
                 "days_since_session", "cs_is_backfill", "pulse_v1"]

    return [
        V1(),
        Composite("P1_v1_reweighted", v1_events, kappa, model="lr"),
        Composite("P2_gbm_buy_only", nos + ["pulse_v1"], 0.0),
        BayesDynamic(static, k=3.0, kappa=kappa),
        Composite("P4_gbm_ipcw", nos + ["pulse_v1"], kappa, weight=ipcw),
        Composite("PS_gbm_with_sensitive", sen + ["pulse_v1"], kappa),
        Composite("P2c_gbm_composite", nos + ["pulse_v1"], kappa),
        Composite("P6_gbm_monotone", [c for c in nos if c not in POLICY_DEPENDENT + REDUNDANT] + ["pulse_v1"],
                  kappa, monotone=True),
        SignedAdditive("P7_signed_additive", static, kappa),
    ]


# ------------------------------------------------------------------ 부호 제약 가법 모델 (당근온도형)
BEHAVIOR = {  # 피처: (변환, 구매 모델에서의 부호)  부호 0 = 제약 없음
    "pulse_v1": ("id", +1),
    "h_n_purchase": ("log1p", +1), "r_purchase_per_complete": ("id", +1),
    "h_n_complete_cs": ("log1p", +1), "h_n_complete_ad": ("log1p", 0),
    "h_n_srev_high": ("log1p", +1), "h_n_srev_vhigh": ("log1p", +1), "h_srev_rel_sum": ("id", +1),
    "h_n_srev_low": ("log1p", -1),
    "h_n_noshow": ("log1p", -1), "h_n_sameday_cancel": ("log1p", -1), "h_n_misconduct": ("log1p", -1),
    "h_n_flagged": ("id", -1),
    "h_n_expire": ("log1p", -1), "r_resp10": ("id", +1),
    "w7d_n_active_day": ("log1p", +1), "w30d_n_active_day": ("log1p", +1), "mean_session_min_7d": ("log1p", +1),
    "w30d_scr_insurance": ("log1p", 0), "w30d_scr_car": ("log1p", 0), "w30d_scr_rewards": ("log1p", 0),
    "w30d_scr_ads_feed": ("log1p", 0),
    "days_since_session": ("log1p", -1),
}


class SignedAdditive(_Base):
    """P★ 후보: logit = 초기값(가입 정보 GBM) + Σ wᵢ·행동ᵢ, 행동 가중치의 부호를 고정.
    → 노쇼·불성실·낮은 평가는 반드시 점수를 내리고, 구매·좋은 평가·상담 완료는 내리지 않는다.
    초기값은 신규 고객의 출발점(가입 시점 정보만으로 학습), 행동 항이 로그에 따라 점수를 움직인다."""

    def __init__(self, name, static_cols, kappa=5.0, l2=1.0, seed=0):
        self.name, self.static_cols, self.kappa, self.l2, self.seed = name, static_cols, kappa, l2, seed

    def _B(self, F):
        cols = {}
        for c, (tf, _) in BEHAVIOR.items():
            v = F[c].astype(float)
            if c == "days_since_session":
                v = v.fillna(200)
            if c == "pulse_v1":
                v = v.fillna(50)
            v = v.fillna(0)
            cols[c] = np.log1p(v.clip(lower=0)) if tf == "log1p" else v
        return pd.DataFrame(cols, index=F.index)

    def _fit_one(self, Z, off, y, signs):
        from scipy.optimize import minimize
        Z = np.asarray(Z, float); y = np.asarray(y, float); off = np.asarray(off, float)
        n, k = Z.shape

        def f(w):
            eta = off + w[0] + Z @ w[1:]
            p = 1 / (1 + np.exp(-eta))
            ll = -np.mean(y * eta - np.logaddexp(0, eta))
            g = np.r_[np.mean(p - y), Z.T @ (p - y) / n]
            return ll + 0.5 * self.l2 / n * np.sum(w[1:] ** 2), g + np.r_[0, self.l2 / n * w[1:]]
        bounds = [(None, None)] + [((0, None) if s > 0 else (None, 0) if s < 0 else (None, None)) for s in signs]
        r = minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B", bounds=bounds)
        return r.x

    def fit(self, Ftr, Ltr):
        d = Ftr.merge(Ltr, on="offer_id")
        self.prior_ = Composite("prior", self.static_cols, self.kappa).fit(Ftr, Ltr)
        pb0, pd0 = self.prior_.components(d)
        B = self._B(d)
        self.mu_, self.sd_ = B.mean(), B.std().replace(0, 1)
        Z = (B - self.mu_) / self.sd_
        signs = np.array([s for _, s in BEHAVIOR.values()])
        a = d.purchase_mature.eq(1).to_numpy()
        self.w_buy_ = self._fit_one(Z[a], _logit(pb0[a]), d.y_purchase[a], signs)
        b = (d.bad_mature.eq(1) & d.y_accept.eq(1) & d.sector.ne("ad")).to_numpy()
        self.w_bad_ = self._fit_one(Z[b], _logit(pd0[b]), d.y_bad[b], -signs)
        return self._set_ref(Ftr)

    def components(self, F):
        pb0, pd0 = self.prior_.components(F)
        Z = ((self._B(F) - self.mu_) / self.sd_).to_numpy()
        eb = _logit(pb0) + self.w_buy_[0] + Z @ self.w_buy_[1:]
        ed = _logit(pd0) + self.w_bad_[0] + Z @ self.w_bad_[1:]
        return 1 / (1 + np.exp(-eb)), 1 / (1 + np.exp(-ed))

    def score(self, F):
        pb, pd_ = self.components(F)
        return _log(pb) + self.kappa * _log(1 - pd_)

    def explain(self, F):
        """행동별 기여(원점수 단위): 데모에서 '점수를 움직인 주요 사건' 표시에 사용."""
        Z = (self._B(F) - self.mu_) / self.sd_
        pb, pd_ = self.components(F)
        cb = Z * self.w_buy_[1:]
        cd = Z * self.w_bad_[1:]
        return cb.sub(cd.mul(self.kappa * pd_, axis=0))  # log(1-p) 의 1차 근사: −p·Δlogit


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
