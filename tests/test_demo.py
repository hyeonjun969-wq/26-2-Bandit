"""웹데모 데이터 규격 점검 (python -m src.demo.build 후 실행)."""
import json

import pytest

from src.etl import config as C

P = C.ROOT / "demo" / "data" / "demo_data.js"


@pytest.fixture(scope="module")
def data():
    if not P.exists():
        pytest.skip("demo_data.js 없음: python -m src.demo.build 먼저 실행")
    s = P.read_text(encoding="utf-8")
    return json.loads(s[s.index("=") + 1:].strip().rstrip(";"))


def test_schema(data):
    assert {"meta", "sellers", "pop", "pool", "timelines", "mbti_compat"} <= set(data)
    nw = len(data["meta"]["weeks"])
    assert all(len(c["pulse_w"]) == nw for c in data["pool"])
    assert all(set(c["whatif"]) == set(data["meta"]["whatif"]) for c in data["pool"])
    for t in data["timelines"]:
        ts = [p["t"] for p in t["points"]]
        assert ts == sorted(ts) and t["points"][0]["type"] == "start"


def test_negative_whatif_never_raises_pulse(data):
    for c in data["pool"]:
        for k in ("noshow", "misconduct", "low_review"):
            assert c["whatif"][k] <= c["now"]["pulse"] + 1e-6, (c["id"], k)


def test_positive_whatif_never_lowers_pulse(data):
    for c in data["pool"]:
        for k in ("complete", "purchase", "good_review"):
            assert c["whatif"][k] >= c["now"]["pulse"] - 1e-6, (c["id"], k)


def test_no_sensitive_in_policy_context():
    from src.policy.final import REQUIRED
    assert not {"cs_age", "cat_gender", "cat_mbti"} & set(REQUIRED)
