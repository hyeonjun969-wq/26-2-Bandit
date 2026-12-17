"""CP5 다회차 시뮬레이터.

로그 전체(1~7월)로 학습한 '환경 모델'이 고객 반응을 만들어 내고, 정책이 고른 A/B/C에 따라
완료·노쇼·불성실·구매·판매자 평가가 생기며, 그 결과로 고객 상태와 Pulse(P★)·v1 점수가 매 회차 갱신된다.

- 고객 집단: 평가 구간 고객의 첫 제안 시점 상태를 복원추출(seed마다 다른 '새 고객 집단')
- 회차: 고객마다 회차당 제안 1건. 섹터는 로그의 섹터 비율에서 뽑되, 보험·자동차는 보상을 한 번 받으면 다시 제안하지 않음
- 보상 금액: 운영 규칙(v1 그룹 × 정책 평균 비율 × 0.7~1.3 난수)
- 정책 평가 지표: 제안당 마진, 구매, 노쇼·불성실, 마지막 회차의 'DB 가치'
  (DB 가치 = Pulse 상위 20% 고객의 환경상 구매 확률 합: 판매자가 상위 고객 DB를 샀을 때 기대 구매 수)

한계: 환경 모델도 같은 로그에서 학습했으므로, 로그에 없는 반응(예: 장기 이탈)은 재현하지 못한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from ..pulse import run_cp2 as RC
from ..policy.data import ARMS, RATE

SECTORS = ["insurance", "car", "ad"]


def _gbm(obj="binary", seed=7):
    # 정책 쪽 결과 모델과 다른 설정·다른 학습 기간(전체)으로 학습해 자기 평가 편향을 줄인다
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=60,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2,
                              random_state=seed, verbose=-1)


class Environment:
    def __init__(self, state_cols):
        self.state_cols = state_cols

    def _X(self, d, arm=None, reward=None):
        X = d[self.state_cols].astype(float).copy()
        for s in SECTORS:
            X[f"sec_{s}"] = (d.sector == s).astype(float).to_numpy()
        arms = d.arm if arm is None else pd.Series(arm, index=d.index)
        for a in ARMS:
            X[f"arm_{a}"] = (arms == a).astype(float).to_numpy()
        rw = d.reward_won if reward is None else pd.Series(reward, index=d.index)
        X["log_reward"] = np.log1p(rw.astype(float).to_numpy())
        X["log_list_fee"] = np.log(d.list_fee.astype(float).to_numpy())
        return X

    def fit(self, d):
        X = self._X(d)
        cm = d.complete_mature.eq(1)
        self.comp = _gbm().fit(X[cm], d.y_complete[cm])
        ns = cm & d.sector.ne("ad") & d.y_complete.eq(0)
        self.noshow = _gbm().fit(X[ns], (d.y_noshow | d.y_sameday_cancel)[ns])
        cc = d.y_complete.eq(1) & d.bad_mature.eq(1)
        self.misc = _gbm().fit(X[cc], d.y_misconduct[cc])
        pc = d.y_complete.eq(1) & d.purchase_mature.eq(1)
        self.buy = _gbm().fit(X[pc], d.y_purchase[pc])
        rv = d.y_complete.eq(1) & d.sector.ne("ad")
        rel = d.loc[rv, "srev_rel"]
        self.p_high = float((rel >= 0.5).mean()); self.p_low = float((d.loc[rv, "srev_stars"] <= 2).mean())
        self.p_review = float(rel.notna().mean())
        return self

    def p_buy_any(self, d):
        """DB 가치 계산용: 보험 상담을 완료했을 때의 환경상 구매 확률 (A 기준)."""
        dd = d.copy(); dd["sector"] = "insurance"; dd["list_fee"] = 70000
        X = self._X(dd, "B", np.full(len(dd), 7000.0))
        return self.comp.predict_proba(X)[:, 1] * self.buy.predict_proba(X)[:, 1]


def reward_amount(list_fee, group, arm, rng):
    rate = np.array([RATE[(g, a)] for g, a in zip(group, arm)]) * rng.uniform(0.7, 1.3, len(arm))
    lo = {"high": (0.04, 0.13), "mid": (-0.026, 0.039), "low": (-0.13, -0.035)}
    rate = np.array([np.clip(r, *lo[g]) for r, g in zip(rate, group)])
    return np.maximum(0, np.round(list_fee * (0.10 + rate), -2))


def v1_group(p):
    return np.where(p >= 65, "high", np.where(p >= 38, "mid", "low"))


def simulate(policy, env, star, pop, cond_pool, rounds=6, n=5000, seed=0, learner=None):
    """policy(d) → (n×3) 확률. learner가 있으면 매 회차 관측으로 갱신(온라인 Thompson)."""
    rng = np.random.default_rng(seed)
    S = pop.sample(n, replace=True, random_state=seed).reset_index(drop=True).copy()
    S["rewarded_insurance"] = 0; S["rewarded_car"] = 0
    sec_p = cond_pool.sector.value_counts(normalize=True)
    log = []
    for r in range(rounds):
        # 섹터 배정 (자격 반영)
        sec = rng.choice(sec_p.index, n, p=sec_p.values)
        sec = np.where((sec == "insurance") & (S.rewarded_insurance == 1), "ad", sec)
        sec = np.where((sec == "car") & (S.rewarded_car == 1), "ad", sec)
        d = S.copy()
        d["sector"] = sec
        pool = {s: cond_pool[cond_pool.sector == s] for s in SECTORS}
        lf = np.zeros(n); up = np.zeros(n)
        for s in SECTORS:
            m = sec == s
            pick = pool[s].sample(m.sum(), replace=True, random_state=seed * 100 + r)
            lf[m] = pick.list_fee.to_numpy(); up[m] = pick.unit_price.to_numpy()
        d["list_fee"] = lf; d["unit_price"] = up
        d["pulse_group_v1"] = v1_group(d.pulse_v1.to_numpy())
        for a in ARMS:
            d[f"exp_reward_{a}"] = np.maximum(0, lf * (0.10 + np.array([RATE[(g, a)] for g in d.pulse_group_v1])))
        pb, pdd = star.components(d)
        d["pulse_star"] = star.to_pulse(star.score(d)); d["p_buy"] = pb; d["p_bad"] = pdd
        d["hour"] = 14
        # 정책 결정
        Pm = policy(d)
        Pm = Pm / Pm.sum(1, keepdims=True)
        u = rng.random(n)
        arm = np.array(ARMS)[(u[:, None] > Pm.cumsum(1)).sum(1).clip(0, 2)]
        rw = reward_amount(lf, d.pulse_group_v1.to_numpy(), arm, rng)
        X = env._X(d, arm, rw)
        comp = rng.random(n) < env.comp.predict_proba(X)[:, 1]
        cs = sec != "ad"
        noshow = cs & ~comp & (rng.random(n) < env.noshow.predict_proba(X)[:, 1])
        misc = comp & (rng.random(n) < env.misc.predict_proba(X)[:, 1])
        buy = comp & ~misc & (rng.random(n) < env.buy.predict_proba(X)[:, 1])
        rev = comp & cs & (rng.random(n) < env.p_review)
        u2 = rng.random(n)
        high = rev & (u2 < env.p_high); low = rev & (u2 > 1 - env.p_low)
        margin = np.where(comp, 0.8 * up * (1 - misc) - rw, 0.0)
        log.append(pd.DataFrame({"round": r, "sector": sec, "arm": arm, "complete": comp, "noshow": noshow,
                                 "misconduct": misc, "purchase": buy, "margin": margin, "reward": np.where(comp, rw, 0),
                                 "pulse_star": d.pulse_star.to_numpy()}))
        if learner is not None:
            dd = d.copy(); dd["arm"] = arm
            learner.update(learner.phi(dd), arm, margin / up)
        # 상태 갱신 (CP2의 행동 반영 규칙 재사용)
        new = S.copy()
        num = [c for c in S.columns if pd.api.types.is_numeric_dtype(S[c])]
        for name, mask in [("complete_cs", comp & cs & ~misc), ("complete_ad", comp & ~cs), ("noshow", noshow),
                           ("decline", ~comp & ~noshow)]:
            if mask.any():
                new.loc[mask, num] = RC.apply_actions(S.loc[mask], [name])[num].to_numpy()
        for name, mask in [("misconduct", misc), ("purchase_cs", buy & cs), ("high_review", high & ~low),
                           ("low_review", low)]:
            if mask.any():
                new.loc[mask, num] = RC.apply_actions(new.loc[mask], [name])[num].to_numpy()
        new.loc[comp & (sec == "insurance"), "rewarded_insurance"] = 1
        new.loc[comp & (sec == "car"), "rewarded_car"] = 1
        S = new
    L = pd.concat(log, ignore_index=True)
    # 마지막 상태의 DB 가치: Pulse 상위 20% 고객의 환경상 구매 확률 합
    S["sector"] = "insurance"; S["list_fee"] = 70000
    final_pulse = star.to_pulse(star.score(S))
    top = np.argsort(-final_pulse)[: n // 5]
    pbuy = env.p_buy_any(S)
    return L, {"db_value_top20": float(pbuy[top].sum()), "db_precision_top20": float(pbuy[top].mean()),
               "db_precision_all": float(pbuy.mean()), "final_pulse_mean": float(final_pulse.mean())}
