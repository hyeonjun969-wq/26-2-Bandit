"""정제·라벨의 정합성."""
import pandas as pd


def test_dedup(events):
    assert events.event_id.is_unique


def test_reward_field_unified(events):
    from src.etl import clean
    T = clean.build_tables(events)
    of = T["offers"]
    assert of.reward_won.notna().all()
    assert ((of.base_reward + of.pulse_adjustment) - of.reward_won).abs().max() < 1e-6
    assert set(of.propensity.round(6)) == {0.333333}


def test_purchase_only_after_completion(events):
    from src.etl import clean, labels
    out = labels.outcome_table(clean.build_tables(events))
    p = out[out.t_purch.notna()]
    assert p.t_paid.notna().all()


def test_outcomes_never_known_before_offer(events):
    """제안 결과는 제안이 수집된 뒤에만 알 수 있어야 함 (취소 시각 이상 보정 확인)."""
    from src.etl import clean, labels
    out = labels.outcome_table(clean.build_tables(events))
    tcols = [c for c in out.columns if c.startswith("t_") and c != "t_purch"]
    bad = {c: int((out[c] < out.offer_ingest).sum()) for c in tcols}
    # 구매 보고는 완료 이후 것만 라벨로 쓰므로 그 부분만 검사 (제안 전 구매 30건은 라벨에서 제외됨)
    valid = out.t_paid <= out.t_purch
    bad["t_purch(valid)"] = int((out.t_purch[valid] < out.offer_ingest[valid]).sum())
    assert not any(bad.values()), bad
