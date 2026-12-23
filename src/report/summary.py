"""한 장 요약 (reports/summary.html): 핵심 결론, Pulse 순 vs 무작위 순 비교, Pulse의 근거, 기존 프로젝트와의 차이.

    python -m src.report.summary      # CP2~CP5와 데모 빌드 뒤에 실행
"""
from __future__ import annotations

import json
from html import escape
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..etl import config as C
from ..pulse import evaluate as E

A = C.ROOT / "artifacts"
STAR, V1 = "raw_P6_gbm_monotone", "raw_P0_v1"
N_BIN = 5                      # 5구간: 구매 189건·불이행 144건이라 더 잘게 나누면 구간당 사건이 너무 적음
W, H = 400, 250                # 작은 차트 크기

CSS = """
.s{--ink:var(--foreground,#191919);--sub:var(--muted-foreground,#666);--line:var(--border,#e4e4e4);--bg:var(--background,#fff);
--soft:var(--muted,#f6f6f6);--blue:light-dark(#257de0,#338ced);--orange:light-dark(#f47230,#e76624);--gray:light-dark(#b4b4b4,#6f6f6f);
color:var(--ink);background:var(--bg);font-family:var(--font-sans,Pretendard,-apple-system,'Segoe UI',sans-serif);line-height:1.6;font-size:14px}
.s h1{font-size:24px;line-height:1.35;margin:0 0 6px}.s h2{font-size:18px;margin:40px 0 6px}.s h3{font-size:14px;margin:0;font-weight:600}
.s p{margin:6px 0 12px}.s .sub{color:var(--sub);font-size:12.5px}
.s ol.key{padding-left:20px;margin:14px 0}.s ol.key li{margin:7px 0}
.s .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:18px;margin:20px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0}
.s .tiles b{display:block;font-size:25px;line-height:1.25;font-weight:600}.s .tiles span{display:block;font-size:12.5px}.s .tiles i{display:block;font-style:normal;color:var(--sub);font-size:12px}
.s .g2{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:26px 28px;margin:16px 0}
.s figure{margin:0;min-width:0}.s svg{width:100%;height:auto;display:block;overflow:visible}.s svg text{fill:var(--sub);font-size:11.5px;font-family:inherit}
.s svg text.v{fill:var(--ink);font-weight:600}.s .lg{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12px;color:var(--sub);margin:4px 0 6px}
.s .lg i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}.s .lg i.b{height:10px}
.s .tw,.s figure.w{overflow-x:auto}.s figure.w svg{min-width:560px}.s table{border-collapse:collapse;width:100%;font-size:13px}.s th,.s td{padding:8px 10px 8px 0;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.s th{font-weight:600;color:var(--sub);font-size:12px}.s td.n,.s th.n{text-align:right;font-variant-numeric:tabular-nums}
.s table.cmp{min-width:620px}.s table.cmp td:first-child{font-weight:600;width:17%}.s table.cmp td:last-child{width:15%;white-space:nowrap}
.s details{margin:8px 0;font-size:13px}.s summary{cursor:pointer;color:var(--sub)}
.s [data-t]{outline:none}.s [data-t]:hover,.s [data-t]:focus{opacity:.8}
#tip{position:absolute;pointer-events:none;background:var(--popover,#fff);color:var(--popover-foreground,#191919);border:1px solid var(--border,#ddd);border-radius:6px;padding:5px 9px;font-size:12px;max-width:240px;display:none;z-index:9;box-shadow:0 2px 8px #0002}
"""
JS = """
(()=>{const t=document.getElementById('tip');const show=(e,x,y)=>{t.textContent=e.dataset.t;t.style.display='block';
const w=document.documentElement.clientWidth;t.style.left=Math.max(4,Math.min(x+12,w-t.offsetWidth-8))+scrollX+'px';t.style.top=(y+14+scrollY)+'px'};
document.querySelectorAll('[data-t]').forEach(e=>{e.addEventListener('pointermove',v=>show(e,v.clientX,v.clientY));
e.addEventListener('pointerleave',()=>t.style.display='none');e.addEventListener('focus',()=>{const r=e.getBoundingClientRect();show(e,r.left,r.bottom)});
e.addEventListener('blur',()=>t.style.display='none')})})();
"""


def pct(v, d=1):
    return f"{v * 100:.{d}f}%"


def won(v):
    return f"{v:+,.0f}원".replace("-", "−")


def tip(s):
    return f'data-t="{escape(s)}" tabindex="0" role="img" aria-label="{escape(s)}"'


def svg(w, h, body, label):
    return f'<svg viewBox="0 0 {w} {h}" role="group" aria-label="{escape(label)}">{body}</svg>'


def legend(*items):
    return "<div class='lg'>" + "".join(f"<span><i class='{k}' style='background:var(--{c});opacity:{o}'></i>{t}</span>"
                                        for c, t, k, o in items) + "</div>"


# ---------------------------------------------------------------- 계산
def binned(d, y, score, n_boot=300):
    """점수 순으로 5구간을 나눠 구간별 비율과 95% CI(고객 단위 부트스트랩), 무작위로 줄 세웠을 때의 95% 범위."""
    d = d.reset_index(drop=True)
    v = d[y].to_numpy(float)
    q = pd.qcut(d[score].rank(method="first"), N_BIN, labels=False).to_numpy()
    rate = np.array([v[q == b].mean() for b in range(N_BIN)])
    bs = []
    for ix in E._cluster_boot_idx(d.customer_id.to_numpy(), n_boot, np.random.default_rng(0)):
        bs.append([v[ix][q[ix] == b].mean() for b in range(N_BIN)])
    lo, hi = np.quantile(bs, [.025, .975], axis=0)
    r = E.top_vs_random(v, d[score], 1 / N_BIN)
    return {"rate": rate, "lo": lo, "hi": hi, "base": v.mean(), "n": len(v), **r}


# ---------------------------------------------------------------- 그림
def chart_bins(b, y0, y1, ticks, d, name):
    L, R, T, B = 44, 78, 14, 34
    X = lambda i: L + 24 + i * (W - L - R - 48) / (N_BIN - 1)                      # noqa: E731
    Y = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)                           # noqa: E731
    s = "".join(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--line)"/>'
                f'<text x="{L - 7}" y="{Y(t) + 4:.1f}" text-anchor="end">{pct(t, 0)}</text>' for t in ticks)
    s += (f'<rect x="{L}" y="{Y(b["rand_hi"]):.1f}" width="{W - R - L}" height="{Y(b["rand_lo"]) - Y(b["rand_hi"]):.1f}" '
          f'fill="var(--gray)" opacity=".28" {tip(f"무작위 순: 평균 {pct(b["base"], d)}, 95% 범위 {pct(b["rand_lo"], d)}~{pct(b["rand_hi"], d)}")}/>')
    s += (f'<line x1="{L}" x2="{W - R}" y1="{Y(b["base"]):.1f}" y2="{Y(b["base"]):.1f}" stroke="var(--sub)" stroke-width="1.5" stroke-dasharray="6 4"/>'
          f'<text x="{W - R + 6}" y="{Y(b["base"]) + 4:.1f}">무작위 {pct(b["base"], d)}</text>')
    s += '<polyline fill="none" stroke="var(--blue)" stroke-width="2" stroke-linejoin="round" points="' + " ".join(
        f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(b["rate"])) + '"/>'
    names = ["하위 20%", "", "중간", "", "상위 20%"]
    for i, v in enumerate(b["rate"]):
        s += f'<line x1="{X(i):.1f}" x2="{X(i):.1f}" y1="{Y(min(b["hi"][i], y1)):.1f}" y2="{Y(max(b["lo"][i], y0)):.1f}" stroke="var(--blue)" stroke-width="1.5" opacity=".55"/>'
        s += f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="5" fill="var(--blue)" stroke="var(--bg)" stroke-width="2"/>'
        s += f'<text x="{X(i):.1f}" y="{H - 12}" text-anchor="middle">{names[i]}</text>'
        if i in (0, N_BIN - 1):
            s += f'<text class="v" x="{X(i) + 9:.1f}" y="{Y(v) + (17 if i == 0 else -8):.1f}">{pct(v, d)}</text>'
        s += (f'<rect x="{X(i) - 18:.1f}" y="{T}" width="36" height="{H - T - B}" fill="transparent" '
              f'{tip(f"Pulse {i + 1}번째 구간(1=하위, 5=상위): {name} {pct(v, d)}, 95% CI {pct(b["lo"][i], d)}~{pct(b["hi"][i], d)}")}/>')
    return svg(W, H, s, f"Pulse 순 5구간별 {name}")


def chart_hist(b, bv, d, name):
    L, R, T, B = 10, 10, 50, 28
    r = b["rand_draws"]
    lo, hi = min(r.min(), b["top_rate"], bv["top_rate"]), max(r.max(), b["top_rate"], bv["top_rate"])
    pad = (hi - lo) * .08
    lo, hi = lo - pad, hi + pad
    step = max(np.ptp(r) / 18, 1 / b["k"])                                         # 비율은 1/k 단위: 빈 칸이 생기지 않게 맞춤
    step = np.ceil(step * b["k"]) / b["k"]
    edges = np.arange(r.min() - .5 / b["k"], r.max() + step, step)
    cnt, _ = np.histogram(r, edges)
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)                           # noqa: E731
    Y = lambda c: H - B - c / cnt.max() * (H - T - B)                              # noqa: E731
    s = "".join(f'<rect x="{X(edges[i]) + 1:.1f}" y="{Y(c):.1f}" width="{X(edges[i + 1]) - X(edges[i]) - 2:.1f}" height="{H - B - Y(c):.1f}" fill="var(--gray)" '
                f'{tip(f"무작위 {pct(edges[i], d)}~{pct(edges[i + 1], d)}: 1,000번 중 {c}번")}/>' for i, c in enumerate(cnt) if c)
    s += f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="var(--line)"/>'
    for f in (0, .5, 1):
        v = r.min() + f * np.ptp(r)
        s += f'<text x="{X(v):.1f}" y="{H - 10}" text-anchor="middle">{pct(v, d)}</text>'
    for q, col, lab, y in ((b, "blue", "Pulse", 13), (bv, "orange", "기존 점수", 32)):
        x = X(q["top_rate"])
        end = x > W * .55
        lx = min([x] + [z for z in (X(b["top_rate"]), X(bv["top_rate"])) if x - 30 < z < x]) if end else x   # 옆 선과 글자가 겹치지 않게
        s += (f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 9}" y2="{H - B}" stroke="var(--{col})" stroke-width="2"/>'
              f'<rect x="{x - 12:.1f}" y="{y - 9}" width="24" height="{H - B - y + 9}" fill="transparent" {tip(f"{lab} 상위 20%: {name} {pct(q["top_rate"], d)} (무작위 {pct(q["rand_mean"], d)}, p={q["p_value"]:.3f})")}/>'
              f'<text class="v" x="{lx + (-7 if end else 7):.1f}" y="{y}" text-anchor="{"end" if end else "start"}">{lab} 상위 20% {pct(q["top_rate"], d)}</text>')
    return svg(W, H, s, f"무작위 20%를 1,000번 뽑은 {name} 분포와 Pulse 상위 20%")


def chart_pairs(rows, lo, hi, ticks, ref):
    """행마다 (이름, 점 목록[(색, 값, 하한, 상한, 설명)])을 그리는 점·구간 차트."""
    w, L, R, rh = 720, 190, 24, 44
    h = rh * len(rows) + 30
    X = lambda v: L + (v - lo) / (hi - lo) * (w - L - R)                           # noqa: E731
    s = "".join(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="4" y2="{h - 26}" stroke="var(--line)"/>'
                f'<text x="{X(t):.1f}" y="{h - 8}" text-anchor="middle">{lab}</text>' for t, lab in ticks)
    s += f'<line x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="4" y2="{h - 26}" stroke="var(--sub)" stroke-width="1.5" stroke-dasharray="6 4"/>'
    for i, (name, pts) in enumerate(rows):
        cy = 4 + rh * i + rh / 2
        s += f'<text class="v" x="0" y="{cy + 4:.1f}">{name}</text>'
        for j, (col, v, a, b, t) in enumerate(pts):
            y = cy + (j - (len(pts) - 1) / 2) * 15
            s += (f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y}" y2="{y}" stroke="var(--{col})" stroke-width="2" stroke-linecap="round"/>'
                  f'<circle cx="{X(v):.1f}" cy="{y}" r="5" fill="var(--{col})" stroke="var(--bg)" stroke-width="2"/>'
                  f'<rect x="{X(a) - 4:.1f}" y="{y - 8}" width="{X(b) - X(a) + 8:.1f}" height="16" fill="transparent" {tip(t)}/>')
    return svg(w, h, s, "점 추정과 95% 신뢰구간")


def chart_events(ev):
    w, rh, mid = 720, 34, 420
    m = max(abs(v) for _, v in ev)
    k = 210 / m
    s = f'<line x1="{mid}" x2="{mid}" y1="0" y2="{rh * len(ev)}" stroke="var(--sub)"/>'
    for i, (n, v) in enumerate(ev):
        y = i * rh + 8
        x, bw = (mid, v * k) if v > 0 else (mid + v * k, -v * k)
        s += (f'<text class="v" x="0" y="{y + 13}">{n}</text><rect x="{x:.1f}" y="{y}" width="{bw:.1f}" height="18" rx="3" fill="var(--{"blue" if v > 0 else "orange"})" '
              f'{tip(f"{n} 뒤 Pulse 평균 변화 {v:+.1f}점")}/>'
              f'<text class="v" x="{x + bw + 7 if v > 0 else x - 7:.1f}" y="{y + 13}" text-anchor="{"start" if v > 0 else "end"}">{f"{v:+.1f}".replace("-", "−")}</text>')
    return svg(w, rh * len(ev), s, "사건별 Pulse 평균 변화")


def table(head, rows, cls=""):
    th = "".join(f"<th class='{'n' if i and not cls else ''}'>{x}</th>" for i, x in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td class='{'n' if i and not cls else ''}'>{x}</td>" for i, x in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='tw'><table class='{cls}'><tr>{th}</tr>{tr}</table></div>"


# ---------------------------------------------------------------- 본문
def compute():
    """요약과 그림(figures.py)이 함께 쓰는 수치."""
    r2 = json.loads((A / "cp2" / "results.json").read_text())
    r4 = json.loads((A / "cp4" / "results.json").read_text())
    s5 = pd.DataFrame(json.loads((A / "cp5" / "results.json").read_text())["summary"]).set_index("policy")
    js = (C.ROOT / "demo" / "data" / "demo_data.js").read_text(encoding="utf-8")
    demo = json.loads(js[js.index("=") + 1:].strip().rstrip(";"))

    e = pd.read_parquet(A / "cp2" / "eval_scores.parquet")
    dp = e[e.purchase_mature == 1]
    ds = e[(e.bad_mature == 1) & (e.y_accept == 1) & (e.sector != "ad")].assign(ok=lambda d: 1 - d.y_bad)
    P, Pv = binned(dp, "y_purchase", STAR), binned(dp, "y_purchase", V1)
    S, Sv = binned(ds, "ok", STAR), binned(ds, "ok", V1)
    p10, s10 = E.top_vs_random(dp.y_purchase, dp[STAR]), E.top_vs_random(ds.ok, ds[STAR])

    def auc_row(name, d, y):
        t = E.auc_ci(d[y], {"v": d[V1], "p": d[STAR]}, d.customer_id).set_index("score")
        sig = "유의" if t.diff_lo["p"] > 0 else "유의하지 않음"
        pts = [(c, t.auc[k], t.lo[k], t.hi[k], f"{name} · {lab}: AUC {t.auc[k]:.3f}, 95% CI {t.lo[k]:.3f}~{t.hi[k]:.3f}")
               for k, c, lab in (("p", "blue", "Pulse"), ("v", "orange", "기존 점수"))]
        return (name, pts), [name, f"{t.auc['p']:.3f}", f"{t.auc['v']:.3f}",
                             f"{t.diff_vs_base['p']:+.3f} [{t.diff_lo['p']:+.3f}, {t.diff_hi['p']:+.3f}]".replace("-", "−"), sig], t
    specs = [("구매 (전체)", dp, "y_purchase"), ("구매 · 보험", dp[dp.sector == "insurance"], "y_purchase"),
             ("구매 · 자동차", dp[dp.sector == "car"], "y_purchase"), ("구매 · 광고", dp[dp.sector == "ad"], "y_purchase"),
             ("성실이행 (상담)", ds, "ok")]
    aucs = [auc_row(*x) for x in specs]

    ko = {"purchase": "상담 후 구매", "good_review": "판매자 호평", "complete": "상담 완료", "noshow": "노쇼",
          "low_review": "판매자 혹평", "misconduct": "불성실 확정"}
    ev = [(ko[k], float(np.mean([c["whatif"][k] - c["now"]["pulse"] for c in demo["pool"]]))) for k in ko]
    wrong = sum(any((c["whatif"][k] - c["now"]["pulse"]) * (1 if k in ("purchase", "good_review", "complete") else -1) < -1e-6 for k in ko)
                for c in demo["pool"])

    mg = pd.DataFrame(r4["ope"]).query("metric == 'margin'").set_index("policy")
    pol = [("B4 Thompson (최종 후보)", "B4 Thompson (Pulse 맥락)", "B4 Thompson (Pulse 맥락, 고정)"),
           ("항상 A", "B1 항상 A", "B1 항상 A"), ("모델 기반 (DM)", "B5 모델 기반 최적 (DM)", "B5 모델 기반 최적 (DM)"),
           ("B2' 구간표", "B2' 칸별 최적 (섹터×Pulse구간)", "B2' 칸별 최적 (섹터×Pulse구간)")]
    return SimpleNamespace(r2=r2, r4=r4, s5=s5, demo=demo, dp=dp, ds=ds, P=P, Pv=Pv, S=S, Sv=Sv, p10=p10, s10=s10,
                           aucs=aucs, ev=ev, wrong=wrong, mg=mg, pol=pol)


def build():
    x = compute()
    r2, r4, s5, demo, dp, ds, P, Pv, S, Sv = x.r2, x.r4, x.s5, x.demo, x.dp, x.ds, x.P, x.Pv, x.S, x.Sv
    p10, s10, aucs, ev, wrong, mg, pol = x.p10, x.s10, x.aucs, x.ev, x.wrong, x.mg, x.pol
    ap, as_ = aucs[0][2], aucs[4][2]
    ptxt = lambda k: f"{won(mg.DR_diff[k])} [{mg.DR_diff_lo[k]:+,.0f}, {mg.DR_diff_hi[k]:+,.0f}]".replace("-", "−")  # noqa: E731
    f_pol = chart_pairs([(n, [("blue" if i == 0 else "gray", mg.DR_diff[k], mg.DR_diff_lo[k], mg.DR_diff_hi[k], f"{n}: {ptxt(k)}")])
                         for i, (n, k, _) in enumerate(pol)], -400, 1300, [(t, f"{t:+,}원".replace("-", "−") if t else "무작위") for t in (-400, 0, 400, 800, 1200)], 0)
    b4 = pol[0][1]
    cu = r2["customer_level"]["P6_gbm_monotone"]
    c10, cr, cv = cu["per_offer_top10"], cu["per_offer_random"], r2["customer_level"]["P0_v1"]["per_offer_top10"]

    lg1 = legend(("blue", "Pulse 순으로 정렬 (세로선 95% CI)", "", 1), ("gray", "무작위 순으로 정렬 (95% 범위)", "b", .5))
    lg2 = legend(("gray", "무작위 20% (1,000번)", "b", 1), ("blue", "Pulse 상위 20%", "", 1), ("orange", "기존 점수(v1) 상위 20%", "", 1))
    seg = lambda b, d: [pct(v, d) for v in b["rate"]]                              # noqa: E731

    cmp_rows = [
        ["Pulse가 뜻하는 것", "제안 한 건의 확률 곱: 수락 × 성실 완료 × 구매", "고객 한 명의 점수(0~100): 구매 확률과 불성실 확률을 결합", "새로 설계"],
        ["Pulse 검증", "상위 10%와 무작위의 비율만 (자동차 제외)", "신뢰구간, 무작위 1,000회, 섹터별 비교, 후보 9개", "개선"],
        ["행동과 점수의 방향", "보장 없음", f"사건 6종에서 반대로 움직인 고객 {wrong}명 / {len(demo['pool']):,}명 (테스트로 고정)", "개선"],
        ["미래 정보 차단", "방법 기록 없음", "수집 시각 기준 피처·라벨, 누수 테스트", "개선"],
        ["민감 속성", "언급 없음", "성별·연령·MBTI 제외 (넣어도 성능 차이 없음)", "개선"],
        ["체리피커", "점검 없음", f"점검했으나 줄이지 못함 ({pct(c10['cherry'])}, 무작위 {pct(cr['cherry']['mean'])})", "문제 확인"],
        ["리워드 정책", "선형 Thompson, 한 번 학습", "선형 Thompson, 한 번 학습. 새 Pulse를 맥락으로 사용", "비슷"],
        ["정책 성과 (무작위 대비)", "+205원 (+4.3%)", f"{won(mg.DR_diff[b4])} ({mg.DR_diff[b4] / mg.DR['B0 무작위(로깅)'] * 100:+.1f}%), 유의하지 않음", "입증 안 됨"],
        ["평가 표본", "확정 제안 21,236건", f"확정 제안 {r4['n_margin']:,}건 (마진 기준)", "기존이 큼"],
        ["예산 제약", "섹터별 예산과 비용 가중치", "없음", "기존이 나음"],
        ["장기 효과", "오프라인 RL 비교, 이월효과 직접 검증", "다회차 시뮬레이터만", "기존이 나음"],
        ["판매자 웹데모", "없음", "있음 (고객 추적, 매칭 순위, 신규 판매자 추천)", "추가"]]
    fix_rows = [["구매 예측 AUC (기존 점수)", "0.638 (0.474)", f"{ap.auc['p']:.3f} ({ap.auc['v']:.3f})", "결론 유지, 수치 하락"],
                ["상위 10% 구매율", "무작위의 2.53배", f"{p10['lift']:.2f}배", "결론 유지, 수치 하락"],
                ["체리피커", "기존 점수의 절반 수준", "줄이지 못함", "주장 철회"],
                ["정책 마진 이득", "+260원, 유의", f"{won(mg.DR_diff[b4])}, 유의하지 않음", "주장 철회"],
                ["구매 뒤 점수가 내려간 고객", "35%", "0%", "문제 해결"]]

    return f"""
<h1>Pulse는 구매할 고객을 가려냅니다. 리워드 정책의 이득은 아직 입증되지 않았습니다.</h1>
<p class="sub">학습 2026-01-05~04-30, 평가 5월 이후 확정된 제안. 합성 데이터이므로 실제 시장 효과로 해석하면 안 됩니다.</p>
<ol class="key">
<li><b>Pulse 상위 고객이 더 많이 삽니다.</b> 상위 20%의 구매율은 {pct(P['top_rate'], 2)}로 무작위({pct(P['base'], 2)})의 {P['lift']:.1f}배입니다. 기존 점수(v1) 상위 20%는 {pct(Pv['top_rate'], 2)}로 무작위보다 낮습니다.</li>
<li><b>Pulse 하위 고객은 약속을 덜 지킵니다.</b> 상담 수락 뒤 성실이행률이 하위 20%는 {pct(S['rate'][0])}, 상위 20%는 {pct(S['rate'][-1])}입니다.</li>
<li><b>리워드 정책은 유망한 후보 단계입니다.</b> 무작위보다 제안당 {won(mg.DR_diff[b4])} 높게 추정되지만 95% CI가 0을 포함합니다.</li>
</ol>
<div class="tiles">
<div><b>{P['lift']:.1f}배</b><span>상위 20% 구매율 ÷ 무작위</span><i>기존 점수 {Pv['lift']:.1f}배</i></div>
<div><b>{ap.auc['p']:.2f}</b><span>구매 예측 AUC</span><i>기존 점수 {ap.auc['v']:.2f}, 무작위 0.50</i></div>
<div><b>{as_.auc['p']:.2f}</b><span>성실이행 예측 AUC</span><i>기존 점수 {as_.auc['v']:.2f}, 무작위 0.50</i></div>
<div><b>{won(mg.DR_diff[b4])}</b><span>정책의 제안당 마진 이득</span><i>95% CI {won(mg.DR_diff_lo[b4])}~{won(mg.DR_diff_hi[b4])}</i></div>
</div>

<h2>1. Pulse 순으로 정렬한 고객과 무작위로 정렬한 고객</h2>
<p>제안을 받은 시점의 Pulse로 고객을 줄 세워 다섯 구간으로 나눴습니다. 무작위로 줄 세우면 각 구간의 비율은 95% 확률로 회색 띠 안에 들어옵니다.</p>
{lg1}
<div class="g2"><figure><h3>구매율</h3>{chart_bins(P, 0, .045, [0, .01, .02, .03, .04], 2, '구매율')}</figure>
<figure><h3>성실이행률 <span class="sub">(세로축 80%부터)</span></h3>{chart_bins(S, .80, 1.0, [.80, .85, .90, .95, 1.0], 1, '성실이행률')}</figure></div>
<p>구매율은 위로 갈수록 오르고, 성실이행률은 <b>하위 20%에서 크게 떨어집니다</b>. Pulse는 살 사람을 위로 올리고, 약속을 어길 사람을 아래로 내립니다.</p>
<p style="margin-top:22px">같은 수(20%)의 고객을 무작위로 1,000번 뽑았을 때의 분포와 비교하면 다음과 같습니다.</p>
{lg2}
<div class="g2"><figure><h3>뽑힌 20%의 구매율 분포</h3>{chart_hist(P, Pv, 2, '구매율')}</figure>
<figure><h3>뽑힌 20%의 성실이행률 분포</h3>{chart_hist(S, Sv, 1, '성실이행률')}</figure></div>
<p>무작위가 Pulse 상위 20% 이상이었던 비율은 구매율 p = {P['p_value']:.3f}, 성실이행률 p = {S['p_value']:.3f}입니다. 성실이행률은 기존 점수의 상위 20%도 비슷하게 높습니다.
상위 10%로 좁히면 구매율은 {pct(p10['top_rate'], 2)}({p10['lift']:.2f}배, p = {p10['p_value']:.3f})로 여전히 높고, 성실이행률은 {pct(s10['top_rate'])}로 무작위와 구분되지 않습니다(p = {s10['p_value']:.2f}).</p>
<details><summary>수치 표와 정의</summary>{table(['', '하위 20%', '2', '3', '4', '상위 20%', '무작위 [95% 범위]'],
 [['구매율', *seg(P, 2), f"{pct(P['base'], 2)} [{pct(P['rand_lo'], 2)}, {pct(P['rand_hi'], 2)}]"],
  ['성실이행률', *seg(S, 1), f"{pct(S['base'])} [{pct(S['rand_lo'])}, {pct(S['rand_hi'])}]"]])}
<p class="sub">구매율: 제안 후 30일(광고 14일) 안에 구매가 보고된 비율. 제안 {P['n']:,}건, 구매 {int(dp.y_purchase.sum())}건. 성실이행률: 보험·자동차 상담을 수락한 뒤 노쇼·당일취소·불성실 판정이 없는 비율. 상담 {S['n']:,}건, 불이행 {int(ds.y_bad.sum())}건. 한 고객이 제안을 여러 번 받으면 여러 번 셉니다.</p></details>

<h2>2. Pulse가 의미 있는 이유</h2>
<p><b>기존 점수보다 구매와 성실이행을 더 잘 맞힙니다.</b> AUC는 산 고객이 사지 않은 고객보다 높은 점수를 받을 확률입니다. 0.5면 동전 던지기와 같습니다.</p>
{legend(("blue", "Pulse", "", 1), ("orange", "기존 점수(v1)", "", 1))}
<figure class='w'>{chart_pairs([a[0] for a in aucs], .3, .8, [(t, f"{t:.1f}") for t in (.3, .4, .5, .6, .7, .8)], .5)}</figure>
<p>구매 전체, 보험, 자동차, 성실이행에서 차이가 통계적으로 유의합니다. 광고는 유의하지 않습니다.</p>
<details><summary>수치 표</summary>{table(['', 'Pulse', '기존 점수', '차이 [95% CI]', '판정'], [a[1] for a in aucs])}</details>
<p style="margin-top:26px"><b>고객의 행동에 맞게 움직입니다.</b> 고객 {len(demo['pool']):,}명에게 사건을 하나씩 더했을 때의 평균 점수 변화입니다. 반대로 움직인 고객은 {wrong}명입니다.</p>
<figure class='w'>{chart_events(ev)}</figure>
<p style="margin-top:20px"><b>다만 한계도 뚜렷합니다.</b></p>
<ul><li><b>한 번 정렬해 오래 쓰면 약합니다.</b> 5월 1일 점수로 상위 10% 고객을 골라 이후를 보면 구매율 {pct(c10['purchase'])}로 무작위({pct(cr['purchase']['mean'])}, 95% 범위 {pct(cr['purchase']['lo'])}~{pct(cr['purchase']['hi'])})와 구분되지 않습니다. 제안할 때마다 새로 계산해 써야 합니다.</li>
<li><b>체리피커를 줄이지 못합니다.</b> 상위 10%의 체리피킹 비율은 {pct(c10['cherry'])}로 무작위 {pct(cr['cherry']['mean'])}, 기존 점수 {pct(cv['cherry'])}보다 낮지 않습니다.</li>
<li><b>거절보다 완료가 늘 높지는 않습니다.</b> 같은 제안을 완료한 경우와 거절한 경우를 비교하면 완료 쪽 점수가 더 낮은 경우가 38% 있습니다.</li></ul>

<h2>3. 리워드 정책의 현재 위치</h2>
<p>무작위로 A/B/C를 줄 때와 비교한 제안당 마진 차이입니다. 선은 95% CI입니다.</p>
<figure class='w'>{f_pol}</figure>
<p>최종 후보 B4는 CI가 0을 포함합니다. B2'는 0을 넘지만 Pulse 입력을 조금 고치기 전에는 +210원이었고 시뮬레이터에서는 {won(s5.margin_per_offer_diff[pol[3][2]])}뿐이라(B4 {won(s5.margin_per_offer_diff[pol[0][2]])}) 불안정합니다. 그래서 B4를 유지하고, 7/6 이후 데이터로 두 정책을 비교할 계획입니다.</p>
<details><summary>수치 표</summary>{table(['정책', '실제 로그 [95% CI]', '시뮬레이터'], [[n, ptxt(k), won(s5.margin_per_offer_diff[z])] for n, k, z in pol])}</details>

<h2>4. 기존 프로젝트와 달라진 점</h2>
<p>기존 프로젝트는 팀 공동 Task 3 중간 보고서입니다. 평가 표본이 달라 금액은 그대로 비교할 수 없습니다.</p>
{table(['항목', '기존 (Task 3)', '이 프로젝트', '변화'], cmp_rows, 'cmp')}
<h3 style="margin-top:28px;font-size:15px">이 프로젝트의 이전 판에서 바로잡은 결론</h3>
<p>이전 판은 구매한 고객을 먼저 "확정"으로 처리해, 완료하고도 사지 않은 보험·자동차 고객이 평가에서 빠졌습니다. 확정 기준을 경과 시간으로 바꾸고 다시 계산했습니다.</p>
{table(['항목', '이전 판', '현재', '결과'], fix_rows, 'cmp')}
"""


def main():
    body = build()
    page = lambda extra: (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'  # noqa: E731
                          f'<title>Pulse 프로젝트 요약</title><style>body{{margin:0}}{CSS}{extra}</style></head><body><main class="s">{body}</main><div id="tip"></div><script>{JS}</script></body></html>')
    out = C.ROOT / "reports" / "summary.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page(".s{max-width:880px;margin:0 auto;padding:40px 24px 80px}"), encoding="utf-8")
    print(out)
    return page


if __name__ == "__main__":
    main()
