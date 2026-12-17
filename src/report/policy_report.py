"""Policy 보고서 (reports/policy_report.html, 단일 파일).

    python -m src.report.policy_report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..etl import config as C
from . import svg
from .pulse_report import CSS

A4 = C.ROOT / "artifacts" / "cp4"
A5 = C.ROOT / "artifacts" / "cp5"
FINAL4 = "B4 Thompson (Pulse 맥락)"
FINAL5 = "B4+ Thompson (Pulse 맥락, 온라인 학습)"
BASE = "B0 무작위(로깅)"


def won(v, sign=False):
    return f"{v:+,.0f}원" if sign else f"{v:,.0f}원"


def main():
    r4 = json.loads((A4 / "results.json").read_text())
    r5 = json.loads((A5 / "results.json").read_text())
    R = pd.DataFrame(r4["ope"])
    mg = R[R.metric == "margin"].set_index("policy")
    order = list(mg.index)
    S5 = pd.DataFrame(r5["summary"]).set_index("policy")
    rob = pd.DataFrame(r4["robustness"]).pivot(index="policy", columns="scale", values="DR")
    rnk = rob.rank(ascending=False, axis=0).astype(int)

    f = mg.loc[FINAL4]
    base_v = mg.loc[BASE, "DR"]
    pur = R[R.metric == "purchase"].set_index("policy")
    eng = R[R.metric == "engage"].set_index("policy")
    act = R[R.metric == "active14"].set_index("policy")
    com = R[R.metric == "complete"].set_index("policy")
    s5f = S5.loc[FINAL5]

    kpis = [
        (won(f["DR_diff"], True), f"제안당 마진, 무작위 대비 (95% CI {f['DR_diff_lo']:+,.0f}~{f['DR_diff_hi']:+,.0f})"),
        (f"{pur.loc[FINAL4, 'DR_diff'] * 100:+.2f}%p", "제안당 구매율 (95% CI 하한 "
                                                         f"{pur.loc[FINAL4, 'DR_diff_lo'] * 100:+.2f}%p)"),
        (won(s5f["margin_per_offer_diff"], True), f"시뮬레이터 제안당 마진 (± {s5f['margin_per_offer_diff_se']:.0f} 표준오차)"),
        ("감소 없음", "가치 고객 참여·14일 재방문 (유의한 변화 없음)"),
    ]

    # 그림 1: 제안당 마진 차이 (DR, 95% CI)
    f1 = svg.dot_whisker([(k, mg.loc[k, "DR_diff"], mg.loc[k, "DR_diff_lo"], mg.loc[k, "DR_diff_hi"]) for k in order],
                         "실제 로그 평가(5~7월): 무작위 대비 제안당 마진 차이 (DR, 95% CI, 원)",
                         -500, 1000, 0, FINAL4, BASE, fmt="{:+,.0f}", left=230)
    # 그림 2: 시뮬레이터 마진 차이 ± 2SE
    order5 = list(S5.index)
    f2 = svg.dot_whisker([(k, S5.loc[k, "margin_per_offer_diff"],
                           S5.loc[k, "margin_per_offer_diff"] - 2 * S5.loc[k, "margin_per_offer_diff_se"],
                           S5.loc[k, "margin_per_offer_diff"] + 2 * S5.loc[k, "margin_per_offer_diff_se"])
                          for k in order5],
                         "시뮬레이터(새 고객 5집단 × 6회차): 무작위 대비 제안당 마진 차이 (± 2 표준오차, 원)",
                         -250, 250, 0, FINAL5, BASE, fmt="{:+,.0f}", left=290)
    # 그림 3: 방향성 (마진 vs DB 지표)
    sel = [BASE, "B1 항상 A", "B1 항상 C", "B2' 칸별 최적 (섹터×Pulse구간)", FINAL4, "B5 모델 기반 최적 (DM)"]
    f3 = svg.dot_whisker([(k, pur.loc[k, "DR_diff"], pur.loc[k, "DR_diff_lo"], pur.loc[k, "DR_diff_hi"]) for k in sel],
                         "구매율 차이 (DR, 95% CI)", -0.008, 0.012, 0, FINAL4, BASE, w=820, fmt="{:+.3f}", left=230)
    f4 = svg.dot_whisker([(k, act.loc[k, "DR_diff"], act.loc[k, "DR_diff_lo"], act.loc[k, "DR_diff_hi"]) for k in sel],
                         "제안 후 14일 접속일 수 차이 (DR, 95% CI)", -0.10, 0.15, 0, FINAL4, BASE, w=820,
                         fmt="{:+.2f}", left=230)

    # 최종 정책의 선택 분포 표
    mix = pd.DataFrame(r4["arm_mix"][FINAL4]).T
    mix.index.name = "칸"
    mix_rows = []
    for k, row in mix.iterrows():
        cells = "".join(f"<td style='background:rgba(37,125,224,{row[a] * 0.6:.2f})'>{row[a] * 100:.0f}%</td>"
                        for a in ["A", "B", "C"])
        mix_rows.append(f"<tr><td>{k}</td>{cells}</tr>")

    # 비교표
    rows = []
    for k in order:
        cls = "star" if k == FINAL4 else "base" if k == BASE else ""
        rows.append(
            f"<tr class='{cls}'><td>{k}</td><td>{won(mg.loc[k, 'DR'])}</td>"
            f"<td>{mg.loc[k, 'DR_diff']:+,.0f} <span class='sub'>[{mg.loc[k, 'DR_diff_lo']:+,.0f}, {mg.loc[k, 'DR_diff_hi']:+,.0f}]</span></td>"
            f"<td>{mg.loc[k, 'SNIPS']:,.0f}</td>"
            f"<td>{com.loc[k, 'DR'] * 100:.1f}%</td><td>{r4['reward_paid'][k]:,.0f}원</td>"
            f"<td>{pur.loc[k, 'DR_diff'] * 100:+.2f}%p</td><td>{eng.loc[k, 'DR_diff'] * 100:+.2f}%p</td>"
            f"<td>{act.loc[k, 'DR_diff']:+.3f}</td>"
            f"<td>{'·'.join(str(rnk.loc[k, s]) for s in [0.7, 1.0, 1.3]) if k in rnk.index else '-'}</td></tr>")
    sim_rows = []
    for k in order5:
        cls = "star" if k == FINAL5 else "base" if k == BASE else ""
        s = S5.loc[k]
        sim_rows.append(
            f"<tr class='{cls}'><td>{k}</td><td>{s['margin_per_offer']:,.0f}원</td>"
            f"<td>{s['margin_per_offer_diff']:+,.0f} ± {s['margin_per_offer_diff_se']:.0f}</td>"
            f"<td>{s['purchase_per_offer'] * 100:.2f}%</td><td>{s['bad_per_offer'] * 100:.2f}%</td>"
            f"<td>{s['reward_per_offer']:,.0f}원</td><td>{s['db_value_top20']:.1f}</td>"
            f"<td>{s['db_value_top20_diff']:+.2f}</td><td>{s['share_A'] * 100:.0f}%</td></tr>")
    rp = r4["replay"]

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Policy 보고서</title><style>{CSS}</style></head>
<body><main>
<h1>Policy 보고서: 리워드 정책과 그 근거</h1>
<div class="sub">정책 학습 2026-02~04 · 실제 로그 평가 2026-05~07 (오프폴리시, 배정 확률 1/3) · 시뮬레이터 5집단 × 6회차 × 5,000명</div>

<div class="lead"><b>결론.</b> 최종 정책은 <b>Pulse를 맥락으로 쓰는 Thompson Sampling</b>(운영 중 계속 학습)입니다.
실제 로그 평가에서 무작위 배정보다 제안당 마진이 <b>{won(f['DR_diff'], True)}</b>(+{f['DR_diff'] / base_v * 100:.1f}%, 95% CI {f['DR_diff_lo']:+,.0f}~{f['DR_diff_hi']:+,.0f}원) 높고,
구매율도 유의하게 높습니다. 시뮬레이터에서도 {won(s5f['margin_per_offer_diff'], True)}(± {s5f['margin_per_offer_diff_se']:.0f})로 앞섭니다.
<b>마진을 키워도 가치 있는 고객 DB는 줄지 않았습니다</b>(두 축이 같은 방향). 그래서 DB 가격 항 없이 마진을 최적화합니다.
v1 그룹만 맥락으로 쓰면 개선이 0에 가깝습니다. <b>개선은 Pulse에서 나옵니다.</b></div>

<div class="kpis">{''.join(f"<div class='kpi'><b>{a}</b><span>{b_}</span></div>" for a, b_ in kpis)}</div>

<h2>1. 실제 로그로 본 정책 비교 (오프폴리시 평가)</h2>
<div class="fig">{f1}</div>
<table><tr><th>정책</th><th>제안당 마진 (DR)</th><th>무작위 대비 [95% CI]</th><th>SNIPS</th><th>완료율</th><th>제안당 리워드</th>
<th>구매율 차이</th><th>가치 고객 참여 차이</th><th>14일 접속일 차이</th><th>순위 (가격 −30%·기준·+30%)</th></tr>{''.join(rows)}</table>
<div class="cap">평가 구간 제안 {r4['n_eval']:,}건(마진은 결과가 확정된 건). DR = 결과 모델 + 배정 확률 보정. 고객 단위 부트스트랩 300회.
가치 고객 참여 = Pulse 66점 이상 고객의 성실한 완료. 순위는 "완료 1건의 가치"(판매자 단가)를 ±30% 바꿔 정책을 다시 학습·평가했을 때의 순위.</div>

<h2>2. 마진과 가치 있는 고객 DB: 같은 방향인가</h2>
<div class="fig">{f3}</div><div class="fig">{f4}</div>
<div class="cap">마진 상위 정책(B2', B4, B5)은 구매율을 올리고 14일 재방문을 줄이지 않습니다. 시뮬레이터의 마지막 회차 DB 가치(Pulse 상위 20% 고객의 기대 구매 수)도 모든 정책이 무작위 대비 ±0.31 이내(전체 약 158)로 같습니다.
그래서 <b>두 축은 충돌하지 않는다</b>고 판정했고, 합의한 규칙(Q2)대로 DB 가격을 목적함수에 넣지 않았습니다.
리워드를 가장 아끼는 "항상 C"만 완료와 재방문을 유의하게 줄였습니다(14일 접속일 {act.loc['B1 항상 C', 'DR_diff']:+.3f}일).</div>

<h2>3. 시뮬레이터: 정책이 Pulse를 바꾸는 다회차 환경</h2>
<div class="fig">{f2}</div>
<table><tr><th>정책</th><th>제안당 마진</th><th>무작위 대비 ± SE</th><th>제안당 구매</th><th>노쇼·불성실</th><th>제안당 리워드</th><th>DB 가치</th><th>DB 가치 차이</th><th>A 비중</th></tr>{''.join(sim_rows)}</table>
<div class="cap">환경 모델은 1~7월 전체 로그로 따로 학습했습니다(정책 쪽 모델과 설정·기간이 다름). 회차마다 고객 행동이 Pulse와 v1 점수를 바꾸고, 보험·자동차는 보상을 한 번 받으면 다시 제안하지 않습니다.
"모델 기반 최적(DM)"과 "항상 A"가 시뮬레이터에서는 더 높지만, 실제 로그 평가에서는 무작위와의 차이가 유의하지 않았습니다. 시뮬레이터도 같은 로그에서 학습했으므로 모델 기반 정책에 유리할 수 있습니다.</div>

<h2>4. 최종 정책이 하는 일</h2>
<table><tr><th>섹터·Pulse 구간</th><th>A (후하게)</th><th>B (보통)</th><th>C (짜게)</th></tr>{''.join(mix_rows)}</table>
<div class="cap">평가 구간 제안에서 최종 정책이 각 정책을 고를 평균 확률. Pulse 33점 미만 = 하, 66점 이상 = 상.</div>
<ul>
<li><b>Pulse 하위 고객에게는 후하게(A).</b> 리워드가 완료를 가장 크게 움직이는 집단입니다. 로그에서 하위 고객의 완료율은 A가 C보다 8%p 높습니다.</li>
<li><b>Pulse 상위 고객에게는 보통(B)이나 짜게(C)도 섞습니다.</b> 리워드를 줄여도 완료율 차이가 작아(상위 고객 A 42.2%, C 38.5%) 리워드 절감이 더 큽니다. 운영 v1의 "상위 그룹일수록 후하게" 원칙과 반대이며, 그 원칙(B6)은 시뮬레이터에서 무작위와 거의 같았습니다.</li>
<li><b>확률로 고릅니다.</b> 사후분포가 불확실한 칸은 여러 정책을 섞어 계속 학습합니다. 제출 형식("제안 시점 정보 → A·B·C 확률")을 그대로 만족합니다.</li>
</ul>

<h2>5. 왜 이 정책인가</h2>
<ul>
<li><b>세 가지 평가에서 모두 무작위보다 나은 유일한 후보군.</b> 실제 로그 DR(CI 하한 {f['DR_diff_lo']:+,.0f}원), 가격 가정 ±30%(모두 2위), 시뮬레이터(+{s5f['margin_per_offer_diff']:.0f} ± {s5f['margin_per_offer_diff_se']:.0f}원)에서 모두 앞섰습니다.
실제 로그 점추정이 가장 높은 B2'(칸별 최적 표, {mg.loc["B2' 칸별 최적 (섹터×Pulse구간)", 'DR_diff']:+,.0f}원)도 통과했지만, 9칸을 학습 평균으로 하나씩 정한 결정적 규칙이라 탐색이 없습니다.
시뮬레이터에서는 Thompson과 같은 수준이었습니다.</li>
<li><b>Thompson Sampling 요구사항 충족.</b> Pulse 그룹과 맥락으로 A·B·C를 고르는 Contextual Bandit입니다. 운영 데이터가 쌓이면 사후분포가 갱신됩니다.</li>
<li><b>Pulse와의 연결.</b> v1 그룹만 쓴 같은 Thompson(B3)은 +{mg.loc['B3 Thompson (v1그룹 맥락)', 'DR_diff']:.0f}원(유의하지 않음)에 그쳤습니다. 개선은 Pulse가 "리워드가 필요한 고객"과 "리워드 없이도 오는 고객"을 구분해 주는 데서 나옵니다.</li>
<li><b>공정성.</b> 성별·연령·MBTI는 정책 입력에 없습니다. Pulse에서도 뺐습니다.</li>
</ul>

<h2>6. 데이터 처리 규칙</h2>
<ul>
<li><b>시점 기준:</b> ingest_time. 맥락의 Pulse는 월별 out-of-time입니다. 예를 들어 5월 제안의 Pulse는 4월 말까지의 데이터로 학습한 모델로 계산했습니다. 정책 학습 라벨은 4/30 시점에 알 수 있던 것만 썼습니다.</li>
<li><b>중복:</b> 같은 event_id 1,563건 중 가장 먼저 수집된 행만 남겼습니다.</li>
<li><b>미확정 결과:</b> 마진은 결과 확정(제안 후 8일, 광고 3일) 건만, 구매는 귀속 창과 보고 지연이 지난 건만, 14일 재방문은 15일이 지난 건만 평가했습니다.</li>
<li><b>배정 확률:</b> 로그의 arm_probability(모두 1/3)를 IPS·SNIPS·DR의 분모로 썼습니다. 정책 확률 π(a|x)는 Thompson 사후분포에서 300번 표본을 뽑아 계산했습니다.</li>
</ul>

<h2>7. 한계</h2>
<ul>
<li>Thompson을 평가 구간에 그대로 흘려보내며 학습시킨 재생 평가에서는 무작위와 차이가 유의하지 않았습니다({rp[FINAL4]['mean_margin']:,.0f} ± {rp[FINAL4]['se']:,.0f}원 vs {rp[BASE]['mean_margin']:,.0f} ± {rp[BASE]['se']:,.0f}원). 재생 평가는 표본의 1/3만 쓰므로 검정력이 낮습니다.</li>
<li>행동 공간은 A/B/C뿐입니다. 금액 자체를 연속으로 바꾸는 정책은 로그에 근거가 없어 시도하지 않았습니다.</li>
<li>판매자 측 반응(리드 품질에 따른 계약 갱신 등)은 시뮬레이터에 없습니다.</li>
<li>합성 데이터이므로 수치를 실제 시장 효과로 해석하면 안 됩니다.</li>
</ul>
</main></body></html>"""
    out = C.ROOT / "reports" / "policy_report.html"
    out.write_text(html)
    print(out)


if __name__ == "__main__":
    main()
