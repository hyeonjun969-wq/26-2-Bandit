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
FINAL5 = "B4 Thompson (Pulse 맥락, 고정)"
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
        (f"{pur.loc[FINAL4, 'DR_diff'] * 100:+.2f}%p", f"제안당 구매율 (95% CI {pur.loc[FINAL4, 'DR_diff_lo'] * 100:+.2f}~{pur.loc[FINAL4, 'DR_diff_hi'] * 100:+.2f}%p)"),
        (won(s5f["margin_per_offer_diff"], True), f"시뮬레이터 제안당 마진 (± {s5f['margin_per_offer_diff_se']:.0f} 난수 오차)"),
        (f"{com.loc[FINAL4, 'DR_diff'] * 100:+.1f}%p", f"완료율 (95% CI {com.loc[FINAL4, 'DR_diff_lo'] * 100:+.1f}~{com.loc[FINAL4, 'DR_diff_hi'] * 100:+.1f}%p)"),
    ]

    # 그림 1: 제안당 마진 차이 (DR, 95% CI)
    f1 = svg.dot_whisker([(k, mg.loc[k, "DR_diff"], mg.loc[k, "DR_diff_lo"], mg.loc[k, "DR_diff_hi"]) for k in order],
                         "실제 로그 평가(5~7월): 무작위 대비 제안당 마진 차이 (DR, 95% CI, 원)",
                         -1000, 1000, 0, FINAL4, BASE, fmt="{:+,.0f}", left=230)
    # 그림 2: 시뮬레이터 마진 차이 ± 2SE
    order5 = list(S5.index)
    f2 = svg.dot_whisker([(k, S5.loc[k, "margin_per_offer_diff"],
                           S5.loc[k, "margin_per_offer_diff"] - 2 * S5.loc[k, "margin_per_offer_diff_se"],
                           S5.loc[k, "margin_per_offer_diff"] + 2 * S5.loc[k, "margin_per_offer_diff_se"])
                          for k in order5],
                         "시뮬레이터(새 고객 5집단 × 6회차): 무작위 대비 제안당 마진 차이 (± 2 표준오차, 원)",
                         -300, 250, 0, FINAL5, BASE, fmt="{:+,.0f}", left=290)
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
            f"<td>{mg.loc[k, 'SNIPS_diff']:+,.0f} <span class='sub'>[{mg.loc[k, 'SNIPS_diff_lo']:+,.0f}, {mg.loc[k, 'SNIPS_diff_hi']:+,.0f}]</span></td>"
            f"<td>{mg.loc[k, 'IPS_diff']:+,.0f} <span class='sub'>[{mg.loc[k, 'IPS_diff_lo']:+,.0f}, {mg.loc[k, 'IPS_diff_hi']:+,.0f}]</span></td>"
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
    cr = r4["complete_rate"]
    hi_, lo_ = cr["Pulse 상"], cr["Pulse 하"]
    db_max = S5.db_value_top20_diff.abs().max()

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Policy 보고서</title><style>{CSS}</style></head>
<body><main>
<h1>Policy 보고서: 리워드 정책과 그 근거</h1>
<div class="sub">정책 학습 2026-03~04 · 실제 로그 평가 2026-05~07 (오프폴리시, 배정 확률 1/3) · 시뮬레이터 5집단 × 6회차 × 5,000명</div>

<div class="lead"><b>결론.</b> 최종 후보는 <b>Pulse를 맥락으로 쓰는 Thompson Sampling</b>(학습 구간에서 한 번 학습한 고정판, B4)입니다. <b>유망하지만 아직 입증되지 않았습니다.</b>
실제 로그 평가에서 무작위 배정보다 제안당 마진이 {won(f['DR_diff'], True)}({f['DR_diff'] / base_v * 100:+.1f}%) 높게 추정되지만, 95% CI가 {f['DR_diff_lo']:+,.0f}~{f['DR_diff_hi']:+,.0f}원으로 0을 포함합니다.
완료율은 {com.loc[FINAL4, 'DR_diff'] * 100:+.1f}%p(95% CI {com.loc[FINAL4, 'DR_diff_lo'] * 100:+.1f}~{com.loc[FINAL4, 'DR_diff_hi'] * 100:+.1f})로 높아졌습니다.
시뮬레이터에서는 {won(s5f['margin_per_offer_diff'], True)}(± {s5f['margin_per_offer_diff_se']:.0f}) 앞섰지만, 항상 A({S5.loc['B1 항상 A', 'margin_per_offer_diff']:+,.0f}원)와 모델 기반(DM, {S5.loc['B5 모델 기반 최적 (DM)', 'margin_per_offer_diff']:+,.0f}원)이 더 높았습니다.
탐색 비교에서는 칸별 최적 표(B2')가 {mg.loc["B2' 칸별 최적 (섹터×Pulse구간)", 'DR_diff']:+,.0f}원으로 가장 높았지만 아래 이유로 결론에 쓰지 않습니다. 7/6 이후 데이터로 한 번 더 확인해야 합니다.</div>

<div class="kpis">{''.join(f"<div class='kpi'><b>{a}</b><span>{b_}</span></div>" for a, b_ in kpis)}</div>

<h2>1. 실제 로그로 본 정책 비교 (오프폴리시 평가)</h2>
<div class="fig">{f1}</div>
<table><tr><th>정책</th><th>제안당 마진 (DR)</th><th>무작위 대비 [95% CI]</th><th>SNIPS 차이</th><th>IPS 차이</th><th>완료율</th><th>제안당 리워드</th>
<th>구매율 차이</th><th>가치 고객 참여 차이</th><th>14일 접속일 차이</th><th>순위 (가격 −30%·기준·+30%)</th></tr>{''.join(rows)}</table>
<div class="cap">평가 구간 제안 {r4['n_eval']:,}건(마진은 환불까지 확정된 {r4['n_margin']:,}건). DR = 결과 모델 + 배정 확률 보정. 고객 단위 부트스트랩 300회.
주 비교는 "B4 대 무작위, 마진 DR" 하나이고 나머지는 탐색 결과입니다(다중 비교 보정 없음).
가치 고객 참여 = Pulse 66점 이상 고객의 성실한 완료. 순위는 "완료 1건의 가치"(판매자 단가)를 ±30% 바꿔 정책을 다시 학습·평가했을 때의 순위.</div>

<h2>2. 마진과 가치 있는 고객 DB: 충돌하는가</h2>
<div class="fig">{f3}</div><div class="fig">{f4}</div>
<div class="cap">B4는 구매율·가치 고객 참여·14일 재방문을 유의하게 바꾸지 않았습니다. 시뮬레이터의 마지막 회차 DB 가치(Pulse 상위 20% 고객의 기대 구매 수)도 모든 정책이 무작위 대비 ±{db_max:.2f} 이내(전체 약 {S5.loc[BASE, 'db_value_top20']:.0f})입니다.
이것은 <b>충돌을 검출하지 못했다</b>는 뜻이지, 두 축이 같은 방향이라는 증거는 아닙니다. 지금 지표는 정책에 거의 반응하지 않습니다. 충돌이 보이지 않아 합의한 규칙(Q2)대로 DB 가격은 목적함수에 넣지 않았습니다.
리워드를 가장 아끼는 "항상 C"는 완료와 재방문을 줄였습니다(14일 접속일 {act.loc['B1 항상 C', 'DR_diff']:+.3f}일).</div>

<h2>3. 시뮬레이터: 정책이 Pulse를 바꾸는 다회차 환경</h2>
<div class="fig">{f2}</div>
<table><tr><th>정책</th><th>제안당 마진</th><th>무작위 대비 ± SE</th><th>제안당 구매</th><th>노쇼·불성실</th><th>제안당 리워드</th><th>DB 가치</th><th>DB 가치 차이</th><th>A 비중</th></tr>{''.join(sim_rows)}</table>
<div class="cap">환경 모델은 1~7월 전체 로그로 따로 학습했습니다(정책 쪽 모델과 설정·기간이 다름). 회차마다 고객 행동이 Pulse와 v1 점수를 바꾸고, 보험·자동차는 보상을 한 번 받으면 다시 제안하지 않습니다.
"항상 A"와 "모델 기반 최적(DM)"이 B4 계열보다 높습니다. ± 값은 고객 집단 5개를 뽑는 난수 오차일 뿐, 환경 모델이 틀렸을 가능성은 담지 않습니다. 시뮬레이터도 같은 로그에서 학습했으므로 독립적인 검증이 아닙니다.</div>

<h2>4. 최종 후보가 하는 일</h2>
<table><tr><th>섹터·Pulse 구간</th><th>A (후하게)</th><th>B (보통)</th><th>C (짜게)</th></tr>{''.join(mix_rows)}</table>
<div class="cap">평가 구간 제안에서 B4가 각 정책을 고를 평균 확률. Pulse 33점 미만 = 하, 66점 이상 = 상.</div>
<ul>
<li><b>Pulse 하위 고객에게는 후하게(A).</b> 리워드가 완료를 가장 크게 움직이는 집단입니다. 로그에서 하위 고객의 완료율은 A {lo_['A'] * 100:.1f}%, C {lo_['C'] * 100:.1f}%로 {(lo_['A'] - lo_['C']) * 100:.1f}%p 차이입니다.</li>
<li><b>Pulse 상위 고객에게는 보통(B)이나 짜게(C)도 섞습니다.</b> 리워드를 줄였을 때 완료율 차이가 하위 고객보다 작습니다(상위 고객 A {hi_['A'] * 100:.1f}%, C {hi_['C'] * 100:.1f}%). 운영 v1의 "상위 그룹일수록 후하게" 원칙과 반대이며, 그 원칙(B6)은 시뮬레이터에서 무작위와 {S5.loc['B6 v1식 (상위 그룹일수록 후하게)', 'margin_per_offer_diff']:+,.0f}원 차이였습니다.</li>
<li><b>확률로 고릅니다.</b> 사후분포가 불확실한 칸은 여러 정책을 섞어 계속 학습합니다. 제출 형식("제안 시점 정보 → A·B·C 확률")을 그대로 만족합니다.</li>
</ul>

<h2>5. 왜 이 정책인가</h2>
<ul>
<li><b>여러 평가에서 점추정이 일관되게 양수입니다.</b> 실제 로그 DR {f['DR_diff']:+,.0f}원, SNIPS {f['SNIPS_diff']:+,.0f}원, IPS {f['IPS_diff']:+,.0f}원이고 가격 가정 ±30%에서도 모두 무작위보다 높습니다. 다만 세 추정치 모두 CI가 0을 포함하고, 점추정이 가장 높은 정책은 아닙니다.</li>
<li><b>다시 고르지 않았습니다.</b> 점추정은 B2', DM, 항상 A가 더 높습니다. 같은 평가 구간을 보고 정책을 또 바꾸면 우연히 좋아 보이는 것을 고르게 되므로, 기존 후보를 유지하고 새 데이터로 확인하기로 했습니다.</li>
<li><b>B2'의 {mg.loc["B2' 칸별 최적 (섹터×Pulse구간)", 'DR_diff']:+,.0f}원은 불안정합니다.</b> 95% CI는 0을 넘지만({mg.loc["B2' 칸별 최적 (섹터×Pulse구간)", 'DR_diff_lo']:+,.0f}~{mg.loc["B2' 칸별 최적 (섹터×Pulse구간)", 'DR_diff_hi']:+,.0f}원) 정책 9개를 비교한 것을 보정하면 하한이 0원이고, IPS의 CI는 0을 포함하며, 시뮬레이터에서는 {S5.loc["B2' 칸별 최적 (섹터×Pulse구간)", 'margin_per_offer_diff']:+,.0f}원뿐입니다.
Pulse 입력을 조금 고치기 전에는 +210원이었습니다. 9칸 중 3칸의 선택만 바뀌었는데 480원이 움직였습니다. 새 데이터에서 함께 확인할 두 번째 후보입니다.</li>
<li><b>Thompson Sampling 요구사항 충족.</b> Pulse와 맥락으로 A·B·C를 확률적으로 고르는 Contextual Bandit입니다. 운영 중 계속 학습하는 B4+는 확장안입니다.</li>
<li><b>Pulse의 기여는 확인되지 않았습니다.</b> v1 그룹만 쓴 같은 Thompson(B3)은 {mg.loc['B3 Thompson (v1그룹 맥락)', 'DR_diff']:+,.0f}원, Pulse를 쓴 B4는 {f['DR_diff']:+,.0f}원이지만 둘 다 유의하지 않습니다.</li>
<li><b>공정성.</b> 성별·연령·MBTI는 정책 입력에 없습니다. Pulse에서도 뺐습니다.</li>
</ul>

<h2>6. 데이터 처리 규칙</h2>
<ul>
<li><b>시점 기준:</b> ingest_time. 맥락의 Pulse는 월별 out-of-time입니다. 예를 들어 5월 제안의 Pulse는 4월 말까지의 데이터로 학습한 모델로 계산했습니다. 정책 학습 라벨은 4/30 시점에 알 수 있던 것만 썼습니다.</li>
<li><b>중복:</b> 같은 event_id 1,563건 중 가장 먼저 수집된 행만 남겼습니다.</li>
<li><b>미확정 결과:</b> 마진은 환불까지 끝나는 25일이 지난 건만(관측된 최대 환불 지연 19.6일), 구매는 제안 후 30일(광고 14일)이 지난 건만, 14일 재방문은 15일이 지난 건만 평가했습니다.</li>
<li><b>배정 확률:</b> 로그의 arm_probability(모두 1/3)를 IPS·SNIPS·DR의 분모로 썼습니다. 정책 확률 π(a|x)는 Thompson 사후분포에서 300번 표본을 뽑아 계산했습니다.</li>
</ul>

<h2>7. 한계</h2>
<ul>
<li>이전 판은 마진을 8일 만에 확정해 최근 제안의 환불이 빠졌고, B4의 이득이 유의하다고(+260원, CI +43~+464) 보고했습니다. 환불까지 확정된 표본에서는 유의하지 않습니다.</li>
<li>시점별 Pulse를 3월부터만 만들 수 있어 정책 학습 표본이 작습니다(마진 확정 {r4['n_train_margin']:,}건).</li>
<li>온라인 학습판(B4+)을 평가 구간에 흘려보내며 학습시킨 재생 평가에서도 무작위와 차이가 유의하지 않았습니다({rp[FINAL4]['mean_margin']:,.0f} ± {rp[FINAL4]['se']:,.0f}원 vs {rp[BASE]['mean_margin']:,.0f} ± {rp[BASE]['se']:,.0f}원). 재생 평가는 표본의 1/3만 쓰므로 검정력이 낮습니다.</li>
<li>행동 공간은 A/B/C뿐입니다. 금액 자체를 연속으로 바꾸는 정책은 로그에 근거가 없어 시도하지 않았습니다.</li>
<li>판매자 측 반응(리드 품질에 따른 계약 갱신 등)은 시뮬레이터에 없습니다.</li>
<li>합성 데이터이므로 수치를 실제 시장 효과로 해석하면 안 됩니다.</li>
</ul>
</main></body></html>"""
    out = C.ROOT / "reports" / "policy_report.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print(out)


if __name__ == "__main__":
    main()
