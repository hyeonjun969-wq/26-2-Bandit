"""임의 시각 t의 고객 피처 (데모의 score_pulse와 고객 단위 평가에 사용)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..etl import features as FE


def last_v1(out: pd.DataFrame, q: pd.DataFrame, tcol="t") -> pd.Series:
    """t 이전에 마지막으로 관측된 v1 점수. 관측이 없으면 신규 가입자는 50, 그 외 NaN."""
    o = out[["customer_id", "offer_ingest", "pulse_v1"]].sort_values("offer_ingest")
    qq = q[["customer_id", tcol]].reset_index().sort_values(tcol)
    m = pd.merge_asof(qq, o, left_on=tcol, right_on="offer_ingest", by="customer_id", allow_exact_matches=False)
    return m.set_index("index").sort_index()["pulse_v1"]


def customer_snapshot(T: dict, out: pd.DataFrame, S: pd.DataFrame, customers, t) -> pd.DataFrame:
    q = pd.DataFrame({"customer_id": list(customers)})
    q["t"] = pd.Timestamp(t) if not isinstance(t, pd.Series) else t.values
    q["t"] = q["t"].astype("datetime64[ns]")  # 이벤트 시각과 단위를 맞춤 (merge_asof 조건)
    F = FE.customer_features(T, out, q, "t", S=S).join(FE.static_customer(T, q, "t"))
    v1 = last_v1(out, q)
    newbie = T["customers"].set_index("customer_id").reindex(q.customer_id).is_backfill.eq(False).to_numpy()
    F["pulse_v1"] = np.where(v1.isna() & newbie, 50.0, v1)
    F.insert(0, "customer_id", q.customer_id.values)
    F.insert(1, "t", q.t.values)
    return F
