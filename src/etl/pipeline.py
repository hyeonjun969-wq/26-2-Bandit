"""정제 → 결과표 → 라벨 → 피처를 한 번에 만들고 data/clean 에 저장.

    python -m src.etl.pipeline            # 전체 기간
cutoff를 주면 ingest_time <= cutoff 인 이벤트만 사용 (누수 테스트와 시점별 재현에 사용).
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from . import clean, config as C, features, labels


def build(ev: pd.DataFrame, cutoff: pd.Timestamp | None = None, as_of: pd.Timestamp | None = None) -> dict:
    if cutoff is not None:
        ev = ev[ev.ingest_time <= cutoff]
    T = clean.build_tables(ev)
    out = labels.outcome_table(T)
    S = features.customer_stream(T, out)
    F = features.offer_features(T, out, S)
    L = labels.labels_as_of(out, as_of if as_of is not None else (cutoff or C.DATA_END))
    return {"tables": T, "outcomes": out, "stream": S, "features": F, "labels": L}


def split_label(offer_time: pd.Series) -> pd.Series:
    return pd.Series(pd.NA, index=offer_time.index, dtype="object").mask(
        offer_time <= C.TRAIN_END, "train").fillna("eval")


def _save(df: pd.DataFrame, path) -> None:
    """리스트가 섞인 object 열은 '|'로 이어 문자열로 저장."""
    df = df.copy()
    for c in df.columns[df.dtypes == object]:
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: "|".join(map(str, v)) if isinstance(v, list)
                              else (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v))
    df.to_parquet(path, index=False)


def main() -> None:
    ev, stats = clean.load_events()
    B = build(ev)
    C.CLEAN.mkdir(parents=True, exist_ok=True)
    for name in ["customers", "sellers", "seller_fee_history", "offers", "sessions",
                 "seller_reviews", "purchases", "misconduct", "cancellations"]:
        _save(B["tables"][name], C.CLEAN / f"{name}.parquet")
    out = B["outcomes"]
    _save(out, C.CLEAN / "offer_outcomes.parquet")
    F = B["features"]
    F["split"] = split_label(F.offer_time)
    _save(F, C.CLEAN / "offer_features.parquet")
    # 라벨: 평가용(추출 시점 기준)과 학습용(학습 컷오프 기준) 두 벌
    labels.labels_as_of(out, C.DATA_END).to_parquet(C.CLEAN / "labels_asof_data_end.parquet", index=False)
    labels.labels_as_of(out, C.TRAIN_END).to_parquet(C.CLEAN / "labels_asof_train_end.parquet", index=False)
    clean.load_matches().to_parquet(C.CLEAN / "match_candidates.parquet", index=False)
    (C.CLEAN / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print("saved to", C.CLEAN, stats, file=sys.stderr)


if __name__ == "__main__":
    main()
