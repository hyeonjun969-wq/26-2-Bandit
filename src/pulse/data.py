"""Pulse 학습·평가용 데이터. 학습 라벨은 학습 컷오프 시점 기준, 평가 라벨은 추출 시점 기준."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..etl import config as C

SENSITIVE = ["cs_age", "cat_gender", "cat_mbti"]
OFFER_CONTEXT = ["sector", "condition", "seller_id", "arm", "reward_won", "propensity", "expires_in_hours",
                 "fee_multiplier", "hour", "dow", "offer_time", "offer_ingest", "pulse_v1", "pulse_group_v1",
                 "offer_id", "customer_id", "split", "cs_known", "cat_interest_tags"]


def load(clean_dir=C.CLEAN):
    F = pd.read_parquet(clean_dir / "offer_features.parquet")
    Ltr = pd.read_parquet(clean_dir / "labels_asof_train_end.parquet")
    Lev = pd.read_parquet(clean_dir / "labels_asof_data_end.parquet")
    out = pd.read_parquet(clean_dir / "offer_outcomes.parquet")
    return F, Ltr, Lev, out


def customer_feature_cols(F: pd.DataFrame, sensitive: bool = True) -> list[str]:
    """Pulse는 고객 단위 점수: 제안 맥락(섹터·판매자·리워드 등)은 넣지 않는다."""
    cols = [c for c in F.columns if c not in OFFER_CONTEXT]
    if not sensitive:
        cols = [c for c in cols if c not in SENSITIVE]
    return cols


def design(F: pd.DataFrame, cols: list[str], cats: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """범주형은 학습 데이터의 범주로 고정해 category로 변환. (X, cats) 반환."""
    X = F[cols].copy()
    cats = {} if cats is None else cats
    fit = not cats
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            if fit:
                cats[c] = sorted(X[c].dropna().astype(str).unique())
            X[c] = pd.Categorical(X[c].astype("object").where(X[c].notna()), categories=cats[c])
        elif pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(float)
    return X, cats
