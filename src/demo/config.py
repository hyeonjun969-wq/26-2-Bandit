"""웹데모 빌드 설정. 알고리즘·데이터 교체는 여기서."""
from pathlib import Path

from ..etl import config as C

# 교체 지점: "모듈경로:클래스" (src/demo/adapters.py 인터페이스를 따르는 클래스)
PULSE = "src.demo.adapters:PStarPulse"
POLICY = "src.demo.adapters:ThompsonPolicy"

OUT_DIR = C.ROOT / "demo" / "data"
NOW = C.DATA_END                       # 데모의 '현재' 시각 (가상 이벤트 주입 기준)
WEEK_START = "2026-01-05"              # 주간 재생 시작 (월요일)
POOL_SIZE = 3000                       # 매칭 후보 고객 풀 크기 (화면 성능용 표본)
N_TIMELINE = 32                        # 고객 타임라인 예시 수
SEED = 7

# 판매자 화면에서 '이 고객에게 지금 제안하면' 계산에 쓰는 대표 조건 (섹터별 가장 흔한 조건)
REP_CONDITION = {"insurance": ("ins_video_30", 50000), "car": ("car_video_30", 50000), "ad": ("ad_30s", 600)}

# 가상 이벤트: 고객 스트림에 더할 행(피처 증가분)과 운영 v1 점수 변화(운영 규칙 3절).
# 제안·수락 기록은 그대로 두고 "결과"만 더한다 (결과 자체의 효과를 보기 위해). 혹평은 평가 수를 늘리지 않고 상대 별점 합만 낮춤.
WHATIF = {
    "complete": {"label": "상담 완료", "v1": +8,
                 "rows": dict(n_complete=1, n_complete_cs=1)},
    "purchase": {"label": "상담 후 구매", "v1": +18,
                 "rows": dict(n_complete=1, n_complete_cs=1,
                              n_purchase=1, n_purchase_cs=1, purchase_amount_sum=1_000_000)},
    "good_review": {"label": "판매자 호평", "v1": +10,
                    "rows": dict(n_srev=1, n_srev_high=1, n_srev_vhigh=1, srev_rel_sum=1.2)},
    "low_review": {"label": "판매자 혹평(별 2개 이하)", "v1": -5,
                   "rows": dict(n_srev_low=1, srev_rel_sum=-1.5)},
    "noshow": {"label": "노쇼", "v1": -15,
               "rows": dict(n_noshow=1)},
    "misconduct": {"label": "불성실 확정 (리워드만 받고 조기 이탈)", "v1": -25,
                   "rows": dict(n_misconduct=1,
                                n_misc_early_exit=1)},
}
