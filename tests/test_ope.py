"""오프폴리시 추정량: 참값을 아는 합성 데이터에서 참값을 되찾는지."""
import numpy as np

from src.policy import ope


def test_estimators_recover_known_value():
    rng = np.random.default_rng(0)
    n = 200_000
    x = rng.random(n)
    a = rng.integers(0, 3, n)
    mean = np.column_stack([x, 1 - x, np.full(n, 0.5)])
    y = mean[np.arange(n), a] + rng.normal(0, 0.1, n)
    pi = np.eye(3)[(x < 0.5).astype(int)]                # 항상 더 좋은 쪽을 고르는 정책: 참값 0.75
    r = ope.estimate(pi, np.array(list("ABC"))[a], np.full(n, 1 / 3), y, np.zeros((n, 3)))  # q̂=0 이어도 불편
    for k in ("IPS", "SNIPS", "DR"):
        assert abs(r[k] - 0.75) < 0.01, (k, r[k])
