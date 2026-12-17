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

# 구매 귀속 창 (README): 상담 후 보험 60일, 자동차 90일, 광고 14일
PURCHASE_WINDOW_DAYS = {"insurance": 60, "car": 90, "ad": 14}
# 구매 보고 지연 여유. 관측 최대 지연(보험 5.8, 자동차 10.8, 광고 1.8일)에 여유를 더함
PURCHASE_REPORT_BUFFER_DAYS = {"insurance": 8, "car": 14, "ad": 3}
# 제안 결과(완료/노쇼/취소)가 확정되는 기한. 관측 최대 6.5일 → 8일
OUTCOME_MATURE_DAYS = {"insurance": 8, "car": 8, "ad": 3}
# 불성실 판정 지연. 관측 최대 19.6일 → 25일
MISCONDUCT_MATURE_DAYS = 25

PULSE_GROUP_CUTS = (38, 65)
OPERATING_COST_RATE = 0.20
