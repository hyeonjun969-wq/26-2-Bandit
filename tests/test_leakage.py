"""미래 정보 누수 테스트.

1) 피처: 컷오프 이후 이벤트를 아예 지운 데이터로 만든 피처 == 전체 데이터로 만든 피처
   (컷오프 이전 제안에 한해). 다르면 미래 정보가 섞인 것.
2) 라벨: as_of 시점 라벨은 as_of 이후 이벤트를 지워도 같아야 함.
3) 성숙도: as_of 시점에 '확정'으로 표시된 라벨은 나중에 값이 바뀌면 안 됨 (지연 여유가 충분한지 실증).
"""
import numpy as np
import pandas as pd
import pytest

from src.etl import config as C, labels, pipeline

CUTOFFS = [pd.Timestamp("2026-02-15 12:00:00"), pd.Timestamp("2026-04-30 23:59:59"),
           pd.Timestamp("2026-06-10 08:30:00")]


@pytest.fixture(scope="module")
def full(events):
    return pipeline.build(events)


def _compare(a: pd.DataFrame, b: pd.DataFrame, key: str):
    a = a.set_index(key).sort_index()
    b = b.set_index(key).reindex(a.index)
    num = a.select_dtypes("number").columns
    na, nb = a[num].astype(float), b[num].astype(float)
    bad = ~(np.isclose(na, nb, equal_nan=True, rtol=1e-9, atol=1e-6))
    cols = list(np.array(num)[bad.any(axis=0)])
    assert not cols, f"컷오프 이후 정보가 섞인 열: {cols[:10]}"
    obj = [c for c in a.columns if c not in num]
    for c in obj:
        assert a[c].astype(str).equals(b[c].astype(str)), c


@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_features_do_not_use_future(events, full, cutoff):
    part = pipeline.build(events, cutoff=cutoff)
    Fp = part["features"]
    Ff = full["features"]
    Ff = Ff[Ff.offer_id.isin(Fp.offer_id)]
    assert len(Fp) == len(Ff) > 0
    _compare(Fp.drop(columns=["cat_interest_tags"]), Ff.drop(columns=["cat_interest_tags"]), "offer_id")


@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_labels_as_of_do_not_use_future(events, full, cutoff):
    part = pipeline.build(events, cutoff=cutoff)
    Lp = part["labels"]
    Lf = labels.labels_as_of(full["outcomes"], cutoff)
    Lf = Lf[Lf.offer_id.isin(Lp.offer_id)]
    _compare(Lp, Lf, "offer_id")


@pytest.mark.parametrize("as_of", CUTOFFS[:2])
def test_matured_labels_are_final(full, as_of):
    out = full["outcomes"]
    early = labels.labels_as_of(out, as_of).set_index("offer_id")
    final = labels.labels_as_of(out, C.DATA_END).set_index("offer_id")
    for y, m in [("y_accept", "accept_mature"), ("y_complete", "complete_mature"),
                 ("y_faithful", "faithful_mature"), ("y_bad", "bad_mature"),
                 ("y_purchase", "purchase_mature")]:
        mat = early[m] == 1
        changed = (early.loc[mat, y] != final.loc[mat, y]).sum()
        assert changed == 0, f"{y}: as_of={as_of}에 확정이라 했는데 나중에 바뀐 건 {changed}개"


@pytest.mark.parametrize("m", ["complete_mature", "bad_mature", "faithful_mature", "purchase_mature"])
def test_maturity_depends_only_on_time(full, m):
    """확정 여부가 결과에 따라 갈리면 평가 표본이 치우침: 섹터 안에서 오래된 제안부터 차례로 확정돼야 함."""
    out = full["outcomes"]
    L = labels.labels_as_of(out, C.DATA_END)
    d = pd.DataFrame({"s": out.sector, "t": out.offer_time, "m": L[m]})
    for s, g in d.groupby("s"):
        assert g[g.m == 1].t.max() < g[g.m == 0].t.min(), (m, s)


def test_offers_not_before_feature_events(full):
    """제안 자신의 결과는 그 제안의 피처에 들어가면 안 됨: 첫 제안의 이력은 0."""
    F = full["features"].sort_values("offer_ingest")
    first = F.groupby("customer_id").head(1)
    newbies = first[first.cs_is_backfill == 0]
    assert (newbies.h_n_offer == 0).all()
    assert (newbies.h_n_complete == 0).all()


def test_asof_matches_naive_reference(full):
    """누적합+merge_asof 구현을 '그 시각 이전 이벤트를 직접 더하는' 단순 구현과 대조 (무작위 400건).
    컷오프 테스트는 컷오프를 넘는 누수만 잡으므로, 제안마다 시점을 지키는지는 이 테스트로 확인."""
    S, F = full["stream"], full["features"]
    sample = F.sample(400, random_state=0)
    cols = ["n_offer", "n_complete", "n_purchase", "n_session", "dur_sum", "n_srev_low", "n_misconduct"]
    by_c = {c: g for c, g in S[S.customer_id.isin(sample.customer_id)].groupby("customer_id")}
    for _, r in sample.iterrows():
        g = by_c.get(r.customer_id)
        t = r.offer_ingest
        for c in cols:
            ref = 0.0 if g is None else g.loc[g.t < t, c].sum()
            assert np.isclose(r[f"h_{c}"], ref), (r.offer_id, c, r[f"h_{c}"], ref)
        for c in ["n_session", "n_complete"]:
            ref = 0.0 if g is None else g.loc[(g.t < t) & (g.t >= t - pd.Timedelta(days=7)), c].sum()
            assert np.isclose(r[f"w7d_{c}"], ref), (r.offer_id, "w7d", c)
