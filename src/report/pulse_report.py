"""Pulse 보고서 (reports/pulse_report.html, 단일 파일).

    python -m src.report.pulse_report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..etl import config as C
from . import svg

ART = C.ROOT / "artifacts" / "cp2"
STAR = "P6_gbm_monotone"
NAMES = {
    "P0_v1": "P0 운영 v1 (기준)",
    "P1_v1_reweighted": "P1 v1 사건 가중치 재학습",
    "P2_gbm_buy_only": "P2 GBM 구매만",
    "P2c_gbm_composite": "P2c GBM 구매+성실",
    "P3_bayes": "P3 베이지안 동적 갱신",
    "P4_gbm_ipcw": "P4 미확정 라벨 보정(IPCW)",
    "PS_gbm_with_sensitive": "PS 민감 속성 포함",
    "P6_gbm_monotone": "P★ 방향 고정 GBM (최종)",
    "P7_signed_additive": "P7 부호 제약 가법 모델",
}
ORDER = ["P0_v1", "P1_v1_reweighted", "P3_bayes", "P7_signed_additive", "P2_gbm_buy_only", "P2c_gbm_composite",
         "P4_gbm_ipcw", "PS_gbm_with_sensitive", "P6_gbm_monotone"]
DIRECTION_OK = {"P0_v1": "규칙상 보장", "P1_v1_reweighted": "아니오", "P2_gbm_buy_only": "아니오",
                "P2c_gbm_composite": "아니오", "P3_bayes": "일부", "P4_gbm_ipcw": "아니오",
                "PS_gbm_with_sensitive": "아니오", "P6_gbm_monotone": "예", "P7_signed_additive": "예"}

CSS = """
body{margin:0;background:#fff;color:#191919;font-family:Pretendard,-apple-system,'Segoe UI',sans-serif;line-height:1.6}
main{max-width:880px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:44px 0 10px;padding-top:12px;border-top:1px solid #e6e6e6}
.sub{color:#666;font-size:13px}
.lead{font-size:16px;background:#f5f8fd;border-left:4px solid #257de0;padding:14px 18px;margin:22px 0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
.kpi{border:1px solid #e6e6e6;border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:24px;font-variant-numeric:tabular-nums}
.kpi span{font-size:12px;color:#666}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums;margin:10px 0}
th,td{padding:6px 8px;border-bottom:1px solid #eee;text-align:right} th{background:#fafafa;font-weight:600}
td:first-child,th:first-child{text-align:left}
tr.star td{background:#f0f6fe;font-weight:600} tr.base td{background:#fff6f0}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.fig{margin:18px 0} .cap{font-size:12.5px;color:#666;margin-top:4px}
ul{padding-left:20px} li{margin:4px 0}
code{background:#f4f4f4;padding:1px 4px;border-radius:4px;font-size:12px}
@media (max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}.grid2{grid-template-columns:1fr}}
"""


def pct(v, d=1):
    return f"{v * 100:.{d}f}%"


def main():
    r = json.loads((ART / "results.json").read_text())
    draws = pd.read_parquet(ART / "top10_random_draws.parquet")
    auc_p = {x["score"]: x for x in r["auc_purchase"]}
    auc_s = {x["score"]: x for x in r["auc_sincere"]}
    top = r["top10_purchase_offer"]
    cust = r["customer_level"]
    rnd = cust[STAR]["per_offer_random"]
    sec = pd.DataFrame(r["auc_purchase_by_sector"]).pivot(index="score", columns="sector", values="auc")

    # 체리피커 신호: 최근 30일 리워드 화면 조회량 5분위별 구매율 (평가 구간, 확정 라벨)
    F = pd.read_parquet(C.CLEAN / "offer_features.parquet")
    L = pd.read_parquet(C.CLEAN / "labels_asof_data_end.parquet")
    e = F[F.split == "eval"].merge(L, on="offer_id")
    e = e[e.purchase_mature == 1]
    q = pd.qcut(e.w30d_scr_rewards.rank(method="first"), 5, labels=False)
    rew_q = e.groupby(q).y_purchase.mean().tolist()
    rew_c = e.groupby(q).y_complete.mean().tolist()

    s, v = STAR, "P0_v1"
    lift_s, lift_v = top[s]["lift"], top[v]["lift"]
    kpis = [
        (f"{auc_p[s]['auc']:.2f}", f"구매 예측 AUC (v1 {auc_p[v]['auc']:.2f})"),
        (f"{lift_s:.1f}배", f"상위 10% 구매율 ÷ 무작위 (v1 {lift_v:.1f}배)"),
        (pct(cust[s]['per_offer_top10']['cherry']), f"상위 10% 고객의 체리피킹 비율 (v1 {pct(cust[v]['per_offer_top10']['cherry'])})"),
        (f"{auc_s[s]['auc']:.2f}", f"성실성 AUC (v1 {auc_s[v]['auc']:.2f})"),
    ]

    rows = []
    for n in ORDER:
        cls = "star" if n == s else "base" if n == v else ""
        a, b_ = auc_p[n], auc_s[n]
        c_ = cust[n]["per_offer_top10"]
        rows.append(
            f"<tr class='{cls}'><td>{NAMES[n]}</td>"
            f"<td>{a['auc']:.3f} <span class='sub'>[{a['lo']:.3f}, {a['hi']:.3f}]</span></td>"
            f"<td>{b_['auc']:.3f} <span class='sub'>[{b_['lo']:.3f}, {b_['hi']:.3f}]</span></td>"
            f"<td>{pct(top[n]['top_rate'], 2)}</td><td>{top[n]['lift']:.2f}배</td>"
            f"<td>{pct(c_['purchase'], 2)}</td><td>{pct(c_['cherry'])}</td><td>{DIRECTION_OK[n]}</td></tr>")

    f_auc_p = svg.dot_whisker([(NAMES[n], auc_p[n]["auc"], auc_p[n]["lo"], auc_p[n]["hi"]) for n in ORDER],
                              "구매 예측 AUC (95% CI)", 0.40, 0.75, 0.5, NAMES[s], NAMES[v])
    f_auc_s = svg.dot_whisker([(NAMES[n], auc_s[n]["auc"], auc_s[n]["lo"], auc_s[n]["hi"]) for n in ORDER],
                              "성실성 AUC: 상담 수락 후 노쇼·당일취소·불성실이 없을 확률 (95% CI)",
                              0.40, 0.75, 0.5, NAMES[s], NAMES[v])
    f_hist = svg.histogram_with_lines(draws[s].to_numpy(),
                                      [("최종 Pulse 상위 10%", top[s]["top_rate"], svg.BLUE),
                                       ("v1 상위 10%", top[v]["top_rate"], svg.ORANGE)],
                                      "제안 단위: 상위 10%의 실제 구매율 vs 무작위 10%")
    dec = r["decile_purchase_rate"]
    f_dec = svg.lines_chart([f"{i + 1}" for i in range(10)],
                            [("v1", svg.ORANGE, dec[v]), ("최종 Pulse", svg.BLUE, dec[s])],
                            "점수 십분위별 실제 구매율 (1 = 하위 10%, 10 = 상위 10%)",
                            note="평가 구간(5/1~7/5) 제안 중 구매 라벨이 확정된 10,930건")
    f_cust = svg.grouped_bars(
        ["제안당 구매율", "제안당 체리피킹 비율", "제안당 노쇼·불성실 비율"],
        [("무작위 10%", svg.LIGHT, [rnd["purchase"]["mean"], rnd["cherry"]["mean"], rnd["bad"]["mean"]],
          [(rnd[k]["lo"], rnd[k]["hi"]) for k in ["purchase", "cherry", "bad"]]),
         ("v1 상위 10%", svg.ORANGE, [cust[v]["per_offer_top10"][k] for k in ["purchase", "cherry", "bad"]]),
         ("최종 Pulse 상위 10%", svg.BLUE, [cust[s]["per_offer_top10"][k] for k in ["purchase", "cherry", "bad"]])],
        "판매자가 5/1에 상위 10% 고객 DB를 샀다면: 이후 두 달 실제 행동", h=280,
        note=f"5/1 시점 점수로 고객 {r['customer_level_n']:,}명을 줄 세움. 체리피킹 = 완료해서 리워드만 받고 구매 없음")
    wi = r["dynamics_whatif"]
    f_dyn = svg.diverging_pairs([(k, d["v1"], d[s]["mean"]) for k, d in wi.items()],
                                "같은 제안을 받은 뒤 행동만 다를 때 점수 차이 (평가 제안 전체 평균, 0~100점 척도)")
    f_rew = svg.grouped_bars(["1 (적음)", "2", "3", "4", "5 (많음)"],
                             [("구매율", svg.BLUE, rew_q), ("완료율 ÷ 10", svg.GRAY, [x / 10 for x in rew_c])],
                             "최근 30일 리워드 화면 조회량 5분위별 구매율", h=240,
                             note=f"가장 많이 보는 20%: 완료율은 비슷한데 구매율은 {rew_q[-1] * 100:.1f}%로 가장 낮음 → 체리피커 신호")

    imp = r["importance_buy"]
    imp_rows = "".join(f"<tr><td><code>{k}</code></td><td>{v_ * 100:.1f}%</td></tr>" for k, v_ in list(imp.items())[:10])
    p5 = r["p5_sector_aware"]
    k_tab = "".join(f"<tr><td>{x['kappa']:g}</td><td>{x['auc_purchase']:.3f}</td><td>{x['auc_sincere']:.3f}</td>"
                    f"<td>{x['sum']:.3f}</td></tr>" for x in r["kappa_table"])
    import pickle
    from ..pulse import models as M
    fitted = pickle.load(open(ART / "fitted.pkl", "rb"))
    n_mono = sum(1 for c in fitted[STAR].cols if M.MONOTONE.get(c, 0) != 0)
    stab = r["weekly_stability"]
    stab_s = np.mean([x["spearman_star"] for x in stab]); stab_v = np.mean([x["spearman_v1"] for x in stab])

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pulse 보고서</title><style>{CSS}</style></head>
<body><main>
<h1>Pulse 보고서: 최종 Pulse와 그 근거</h1>
<div class="sub">학습 2026-01-05~04-30 · 평가 2026-05-01~07-05 (시간 홀드아웃) · 모든 피처는 ingest_time 기준으로 과거 정보만 사용</div>

<div class="lead"><b>결론.</b> 최종 Pulse는 <b>P★ 방향 고정 GBM</b>입니다. 운영 v1은 실제 구매를 거의 예측하지 못합니다(구매 AUC {auc_p[v]['auc']:.2f}로 무작위보다 낮음).
v1 상위 10% 고객은 오히려 <b>리워드만 받고 사지 않는 체리피커가 {cust[v]['per_offer_top10']['cherry'] / rnd['cherry']['mean']:.1f}배</b> 많습니다.
P★는 구매 AUC {auc_p[s]['auc']:.2f}, 상위 10% 구매율이 무작위의 <b>{lift_s:.1f}배</b>입니다. 성실성도 v1보다 높고(차이의 95% CI 하한 {auc_s[s]['diff_lo']:+.3f}),
노쇼·불성실·낮은 평가는 반드시 점수를 내리고 구매·좋은 평가는 반드시 올립니다.</div>

<div class="kpis">{''.join(f"<div class='kpi'><b>{a}</b><span>{b_}</span></div>" for a, b_ in kpis)}</div>

<h2>1. 후보 비교</h2>
<table><tr><th>후보</th><th>구매 AUC [95% CI]</th><th>성실성 AUC [95% CI]</th><th>상위10% 구매율</th><th>무작위 대비</th>
<th>상위10% 고객 제안당 구매</th><th>상위10% 고객 체리피킹</th><th>행동 방향 보장</th></tr>{''.join(rows)}</table>
<div class="cap">제안 단위 평가: 평가 구간 제안 중 구매 라벨이 확정된 10,930건(구매 266건). 성실성은 상담 수락 건 중 확정분.
고객 단위: 5/1 시점 점수 기준 상위 10% 고객이 이후 받은 제안 전체. 무작위 10% 고객의 제안당 구매율은 {pct(rnd['purchase']['mean'], 2)}, 체리피킹은 {pct(rnd['cherry']['mean'])}.
CI는 고객 단위 부트스트랩 300회.</div>
<div class="fig">{f_auc_p}</div><div class="fig">{f_auc_s}</div>

<h2>2. Pulse 상위 고객 vs 무작위 고객</h2>
<div class="grid2"><div class="fig">{f_hist}<div class="cap">P★ 상위 10%의 구매율 {pct(top[s]['top_rate'], 2)} [95% CI {pct(top[s]['top_lo'], 2)}~{pct(top[s]['top_hi'], 2)}].
무작위 1,000회의 95% 범위는 {pct(float(np.quantile(draws[s], .025)), 2)}~{pct(float(np.quantile(draws[s], .975)), 2)}이고, 1,000번 중 P★를 넘은 경우는 없음(p ≤ 0.001).</div></div>
<div class="fig">{f_dec}<div class="cap">v1은 십분위가 올라가도 구매율이 오르지 않음. P★는 상위 구간에 구매가 몰림.</div></div></div>
<div class="fig">{f_cust}<div class="cap">판매자가 DB를 사는 상황 그대로: 5/1 시점 점수로 고객을 줄 세우고 이후 두 달의 실제 행동을 봄(받은 제안 수로 나눠 노출 차이 보정).
P★ 상위 10%는 제안당 구매율이 무작위의 {cust[s]['per_offer_top10']['purchase'] / rnd['purchase']['mean']:.1f}배이고, 체리피킹은 무작위와 같은 수준.
v1 상위 10%는 구매율이 무작위와 비슷한 반면 체리피킹은 {cust[v]['per_offer_top10']['cherry'] / rnd['cherry']['mean']:.1f}배.</div></div>

<h2>3. 행동에 따라 어떻게 움직이나 (동적 Pulse)</h2>
<div class="fig">{f_dyn}<div class="cap">평가 제안 10,930건 각각에 대해 "같은 제안을 받고 A를 한 경우"와 "B를 한 경우"의 점수 차이를 계산한 평균. v1은 운영 규칙의 변화량.
P★에서 노쇼·불성실·낮은 평가가 점수를 올린 사례는 0건, 구매·높은 평가가 점수를 내린 사례도 0건(단조 제약).
주간 순위 상관은 P★ {stab_s:.2f}, v1 {stab_v:.2f}. P★가 행동에 더 빨리 반응하되 급변하지는 않음.</div></div>

<h2>4. 왜 P★인가</h2>
<ul>
<li><b>예측력.</b> 구매 AUC가 가장 높은 후보는 P2(구매만, {auc_p['P2_gbm_buy_only']['auc']:.3f})입니다. 다만 P2는 성실성이 v1과 차이가 없습니다({auc_s['P2_gbm_buy_only']['auc']:.3f}).
P★는 구매 AUC를 {auc_p['P2_gbm_buy_only']['auc'] - auc_p[s]['auc']:.3f}만 내주고 성실성 AUC를 v1 대비 유의하게 올린 유일한 후보입니다.</li>
<li><b>행동 방향 보장.</b> 제약이 없는 GBM(P2c)은 데이터상 "상담을 완료하고 사지 않으면 다음 구매 확률이 낮다"는 패턴을 배워, 상담 완료가 점수를 내리는 경우가 생깁니다.
리워드 금액이 Pulse에 연동되므로 성실한 행동이 손해가 되면 안 됩니다. P★는 행동 {n_mono}개의 방향을 고정했습니다.</li>
<li><b>정책과 분리.</b> 받은 리워드 금액과 A/B/C 배정 기록은 Pulse 입력에서 뺐습니다. Track 2 정책이 리워드를 바꿔도 Pulse가 덩달아 움직이는 순환이 생기지 않습니다.</li>
<li><b>민감 속성.</b> 성별·연령·MBTI를 넣은 PS(구매 AUC {auc_p['PS_gbm_with_sensitive']['auc']:.3f})는 같은 구성에서 뺀 P2c({auc_p['P2c_gbm_composite']['auc']:.3f})보다 나아지지 않았습니다.
그래서 합의된 규칙(차이가 작으면 뺌)대로 <b>최종 Pulse에서 모두 제외</b>했습니다.</li>
<li><b>미확정 라벨.</b> IPCW 보정(P4, {auc_p['P4_gbm_ipcw']['auc']:.3f})은 확정 건만 쓴 P2c({auc_p['P2c_gbm_composite']['auc']:.3f})와 차이가 없어, 단순한 확정 건 학습을 유지했습니다.</li>
<li><b>단순 모델의 한계.</b> 해석이 가장 쉬운 P7(부호 제약 가법)과 P3(베이지안 갱신)은 방향은 보장되지만 구매 AUC가 {auc_p['P7_signed_additive']['auc']:.2f}, {auc_p['P3_bayes']['auc']:.2f}에 그쳐 탈락했습니다.</li>
</ul>

<h2>5. Pulse의 정의와 구성</h2>
<ul>
<li>원점수 = log P(구매) + κ·log(1 − P(노쇼·당일취소·불성실 | 상담 수락)), κ = {r['kappa']:g}. 이것을 학습 구간 분포의 백분위로 바꿔 0~100점으로 표시합니다.</li>
<li>κ는 평가 데이터를 보지 않고 정했습니다. 1~3월로 학습하고 4월로 검증해, 구매 AUC와 성실성 AUC의 합이 가장 큰 값을 골랐습니다.</li>
<li>신규 고객의 첫 점수는 가입 정보만으로 정해지고, 이후 행동 로그가 쌓이면서 바뀝니다. 기존 고객은 v1 점수를 입력으로 받아 로그 이전 이력을 이어받습니다.</li>
<li>판매자별 조정(P5): 섹터를 넣어도 섹터 안의 순위는 나아지지 않았습니다(보험 {p5['by_sector']['insurance']:.3f}, 자동차 {p5['by_sector']['car']:.3f}). 그래서 고객 단위 Pulse 하나를 공통으로 쓰고, 섹터별 구매 가능성은 보조 지표로만 보여 줍니다.</li>
</ul>
<div class="grid2"><div>
<table><tr><th>구매 모델 주요 입력</th><th>기여(gain)</th></tr>{imp_rows}</table></div>
<div class="fig">{f_rew}</div></div>
<details><summary class="sub">κ 선택표 (4월 검증)</summary><table><tr><th>κ</th><th>구매 AUC</th><th>성실 AUC</th><th>합</th></tr>{k_tab}</table></details>

<h2>6. 섹터별 구매 AUC</h2>
<table><tr><th>후보</th><th>보험</th><th>자동차</th><th>광고</th></tr>
{''.join(f"<tr class='{'star' if n == s else 'base' if n == v else ''}'><td>{NAMES[n]}</td><td>{sec.loc[n, 'insurance']:.3f}</td><td>{sec.loc[n, 'car']:.3f}</td><td>{sec.loc[n, 'ad']:.3f}</td></tr>" for n in ORDER)}
</table>

<h2>7. 데이터 처리 규칙</h2>
<ul>
<li><b>시점 기준:</b> ingest_time. 제안 시점 피처는 제안 수집 시각보다 엄격히 이전에 수집된 이벤트만 씁니다. 누수 테스트 14개를 통과했습니다(컷오프 절단 비교, 단순 구현 대조, 확정 라벨 불변).</li>
<li><b>중복:</b> 같은 event_id 1,563건 중 가장 먼저 수집된 행만 남겼습니다.</li>
<li><b>미확정 라벨:</b> 구매는 "완료 + 귀속 창(60/90/14일) + 보고 지연 여유"가 지난 건만 확정으로 봤습니다. 학습 라벨은 4/30 시점에 알 수 있던 것만 썼습니다. 평가 구간 상담 건은 56~61%만 확정되어, 확정 건으로만 평가했습니다.</li>
<li><b>데이터 이상:</b> 제안보다 먼저 찍힌 취소 409건은 시각을 보정했고, 제안 전에 보고된 광고 구매 30건은 제외했습니다.</li>
</ul>

<h2>8. 한계</h2>
<ul>
<li>구매 양성이 적어(평가 266건) CI가 넓습니다. 교수자의 7/6 이후 데이터로 미확정 건이 확정되면 다시 평가해야 합니다.</li>
<li>평가 구간의 결과는 로깅 정책(매칭과 무작위 리워드) 아래에서 관측된 것입니다. 정책이 바뀐 뒤의 성능은 CP5 시뮬레이터로 확인합니다.</li>
<li>합성 데이터이므로 수치를 실제 시장 효과로 해석하면 안 됩니다.</li>
</ul>
</main></body></html>"""
    out = C.ROOT / "reports" / "pulse_report.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print(out)


if __name__ == "__main__":
    main()
