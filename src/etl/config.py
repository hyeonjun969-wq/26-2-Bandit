"""경로와 상수. 모든 시각은 KST naive datetime으로 다룬다."""
from pathlib import Path
import os
import pandas as pd

ROOT = Path(os.environ.get("BANDIT_ROOT", Path(__file__).resolve().parents[2]))
RAW = Path(os.environ.get("BANDIT_RAW", ROOT / "data/raw/dynamic_pulse_log_student_v7"))
CLEAN = Path(os.environ.get("BANDIT_CLEAN", ROOT / "data/clean"))

# 추출 시점: 이 시각까지 수집된 이벤트만 존재
DATA_END = pd.Timestamp("2026-07-05 23:59:59")
LOG_START = pd.Timestamp("2026-01-05 00:00:00")
# 시간 홀드아웃: 학습 ~4/30, 평가 5/1~
TRAIN_END = pd.Timestamp("2026-04-30 23:59:59")

# 구매 라벨 기간: 제안 후 이 기간 안에 보고(수집)된 구매만 센다. 기간이 지나면 결과와 무관하게 확정.
# 장기 추적된 제안 기준 포착 비율: 보험 88%, 자동차 66%, 광고 100%
PURCHASE_HORIZON_DAYS = {"insurance": 30, "car": 30, "ad": 14}
# 제안 결과(완료/노쇼/취소)가 확정되는 기한. 관측 최대 6.5일 → 8일
OUTCOME_MATURE_DAYS = {"insurance": 8, "car": 8, "ad": 3}
# 불성실 판정 지연. 관측 최대 19.6일 → 25일
MISCONDUCT_MATURE_DAYS = 25

PULSE_GROUP_CUTS = (38, 65)
OPERATING_COST_RATE = 0.20
