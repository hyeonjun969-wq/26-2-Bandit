"""요약의 핵심 그림 4개를 PNG(reports/figures/)로 저장하고, 설명을 붙여 Word 문서(reports/pulse_figures.docx)로 만듦.

    python -m src.report.figures      # src.report.summary와 같은 산출물을 사용
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

from ..etl import config as C
from .summary import compute, pct, won

OUT = C.ROOT / "reports" / "figures"
BLUE, ORANGE, GRAY, INK, SUB, LINE = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e4e4e4"
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in ("Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Nanum Gothic") if f in have][:1] or ["sans-serif"],
    "font.size": 9.5, "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
    "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
    "xtick.major.size": 0, "xtick.major.pad": 7, "ytick.major.size": 0, "axes.axisbelow": True, "grid.color": LINE, "grid.linewidth": .8})


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def fig_bins(x):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ax, b, d, title, ylim in ((axes[0], x.P, 2, "구매율", (0, .0405)), (axes[1], x.S, 1, "성실이행률 (세로축 80%부터)", (.80, 1.0))):
        i = range(len(b["rate"]))
        ax.axhspan(b["rand_lo"], b["rand_hi"], color=GRAY, alpha=.22, lw=0, label="무작위 순으로 정렬 (95% 범위)")
        ax.axhline(b["base"], color=SUB, lw=1.2, ls=(0, (5, 3)))
        ax.text(4.35, b["base"], f"무작위\n{pct(b['base'], d)}", va="center", color=SUB, fontsize=8.5)
        ax.vlines(i, b["lo"], b["hi"], color=BLUE, lw=1.4, alpha=.5)
        ax.plot(i, b["rate"], color=BLUE, lw=2, marker="o", ms=7.5, mec="white", mew=1.5, label="Pulse 순으로 정렬 (세로선 95% CI)")
        for k, dy in ((0, -13), (4, 7)):
            ax.annotate(pct(b["rate"][k], d), (k, b["rate"][k]), xytext=(7, dy), textcoords="offset points", fontsize=10)
        ax.set(xlim=(-.35, 4.3), ylim=ylim, xticks=[0, 2, 4], xticklabels=["하위 20%", "중간", "상위 20%"])
        ax.set_title(title, loc="left", fontsize=11, pad=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_locator(plt.MultipleLocator(.01 if d == 2 else .05))
        ax.grid(axis="y")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="upper left", bbox_to_anchor=(.04, 1.03), ncol=2, frameon=False, fontsize=9, labelcolor=SUB)
    fig.tight_layout(rect=(0, 0, 1, .95), w_pad=2.5)
    save(fig, "1_pulse_vs_random.png")


def intervals(rows, xlim, ticks, labels, ref, title, name, legend=None):
    """행마다 (이름, [(색, 값, 하한, 상한)])을 점과 구간으로 그림."""
    fig, ax = plt.subplots(figsize=(7.4, .44 * len(rows) + 1.05))
    for i, (_, pts) in enumerate(rows):
        for j, (col, v, lo, hi) in enumerate(pts):
            y = i + (j - (len(pts) - 1) / 2) * .34
            ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(v, y, "o", color=col, ms=7.5, mec="white", mew=1.5, label=legend[j] if legend and i == 0 else None)
    ax.axvline(ref, color=SUB, lw=1.2, ls=(0, (5, 3)), zorder=1.5)
    ax.set(xlim=xlim, ylim=(len(rows) - .45, -.55), xticks=ticks, xticklabels=labels, yticks=range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.grid(axis="x")
    ax.set_title(title, loc="left", fontsize=11, pad=22 if legend else 8)
    if legend:
        ax.legend(loc="lower left", bbox_to_anchor=(-.01, .985), ncol=2, frameon=False, fontsize=9, labelcolor=SUB)
    save(fig, name)


def fig_events(x):
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    v = [e[1] for e in x.ev]
    ax.barh(range(len(v)), v, height=.52, color=[BLUE if a > 0 else ORANGE for a in v])
    for i, a in enumerate(v):
        ax.annotate(f"{a:+.1f}", (a, i), xytext=(5 if a > 0 else -5, 0), textcoords="offset points",
                    ha="left" if a > 0 else "right", va="center")
    ax.axvline(0, color=SUB, lw=1)
    ax.set(xlim=(min(v) - 4, max(v) + 4), ylim=(len(v) - .5, -.5), xticks=[], yticks=range(len(v)))
    ax.set_yticklabels([e[0] for e in x.ev], color=INK)
    ax.set_title("사건 하나를 더했을 때 Pulse의 평균 변화 (점, 0~100 척도)", loc="left", fontsize=11, pad=8)
    save(fig, "3_event_response.png")


def font(style, size, bold=False, color=INK):
    style.font.name, style.font.size, style.font.bold = "Malgun Gothic", Pt(size), bold
    style.font.color.rgb = RGBColor.from_string(color[1:].upper())
    rf = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rf.attrib.pop(qn(f"w:{a}"), None)
    rf.set(qn("w:eastAsia"), "Malgun Gothic")


def document(x, path):
    P, S, n = x.P, x.S, len(x.demo["pool"])
    auc = {r[1][0]: r[2] for r in x.aucs}
    m = {short: (won(x.mg.DR_diff[k]), won(x.mg.DR_diff_lo[k]), won(x.mg.DR_diff_hi[k]), won(x.s5.margin_per_offer_diff[z])) for short, k, z in x.pol}
    b4, a, b2 = m["B4 Thompson (최종 후보)"], m["항상 A"], m["B2' 구간표"]
    ev = {k: f"{v:+.1f}".replace("-", "−") for k, v in x.ev}
    A = lambda t, k: f"{t.auc[k]:.2f}"                                             # noqa: E731
    buy, sin, ad = auc["구매 (전체)"], auc["성실이행 (상담)"], auc["구매 · 광고"]

    sections = [
        ("1. Pulse가 높은 고객이 더 많이 사고, 낮은 고객은 약속을 덜 지킵니다", "1_pulse_vs_random.png",
         "그림 1. Pulse 순으로 나눈 다섯 구간의 구매율과 성실이행률. 회색 띠는 무작위로 정렬했을 때의 95% 범위",
         [f"구매율은 하위 20%의 {pct(P['rate'][0], 2)}에서 상위 20%의 {pct(P['rate'][-1], 2)}까지 구간마다 오릅니다. 상위 20%는 무작위 평균({pct(P['base'], 2)})의 {P['lift']:.1f}배이고, 무작위로 나올 수 있는 범위({pct(P['rand_lo'], 2)}~{pct(P['rand_hi'], 2)})보다 높습니다.",
          f"성실이행률은 하위 20%에서만 {pct(S['rate'][0])}로 크게 낮습니다. 가운데부터 상위까지 세 구간은 모두 96% 안팎으로 비슷합니다. 성실이행에서 Pulse는 우수 고객을 고르기보다 위험한 고객을 걸러내는 데 더 유용합니다."]),
        ("2. Pulse는 기존 점수보다 구매와 성실이행을 더 잘 맞힙니다", "2_auc_vs_v1.png",
         "그림 2. Pulse와 기존 점수(v1)의 예측력(AUC). 점은 추정치, 선은 95% CI, 점선(0.5)은 무작위 수준",
         [f"구매 AUC는 Pulse {A(buy, 'p')}, 기존 점수 {A(buy, 'v')}입니다. 성실이행 AUC는 Pulse {A(sin, 'p')}, 기존 점수 {A(sin, 'v')}입니다. 두 차이 모두 통계적으로 유의합니다.",
          f"섹터별 구매 예측은 보험과 자동차에서 유의하게 낫습니다. 광고는 {A(ad, 'p')} 대 {A(ad, 'v')}로 차이가 유의하지 않습니다. Pulse의 구매 AUC도 0.6 안팎이므로, 구매를 정확히 맞히는 점수가 아니라 고객의 우선순위를 정하는 점수로 써야 합니다."]),
        ("3. Pulse는 고객의 행동에 맞는 방향으로 움직입니다", "3_event_response.png",
         f"그림 3. 고객 {n:,}명에게 사건을 하나씩 더했을 때 Pulse의 평균 변화",
         [f"구매({ev['상담 후 구매']}점), 호평({ev['판매자 호평']}점), 상담 완료({ev['상담 완료']}점) 뒤에는 오릅니다. 노쇼({ev['노쇼']}점), 혹평({ev['판매자 혹평']}점), 불성실 확정({ev['불성실 확정']}점) 뒤에는 내려갑니다. 반대로 움직인 고객은 {x.wrong}명입니다.",
          "나쁜 행동에 따른 하락 폭이 좋은 행동에 따른 상승 폭보다 큽니다. 다만 같은 제안을 완료한 경우와 거절한 경우를 비교하면 완료 쪽 점수가 더 낮은 경우가 38% 남아 있습니다."]),
        ("4. 리워드 정책의 이득은 아직 입증되지 않았습니다", "4_policy_margin.png",
         "그림 4. 무작위로 A/B/C를 줄 때와 비교한 제안당 마진 차이. 점은 추정치, 선은 95% CI",
         [f"최종 후보 B4는 제안당 {b4[0]}으로 추정되지만 95% CI({b4[1]}~{b4[2]})가 0을 포함합니다. 항상 A만 주는 단순한 정책({a[0]})과도 구분되지 않습니다.",
          f"B2'는 {b2[0]}으로 가장 높고 CI도 0을 넘습니다. 다만 여러 정책을 비교한 점을 보정하면 CI 하한이 0원이고, 시뮬레이터에서는 {b2[3]}으로 B4({b4[3]})보다 낮습니다. 그래서 B4를 최종 후보로 유지하고, 새 데이터로 두 정책을 다시 비교해야 합니다."]),
    ]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.3)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    st = doc.styles
    font(st["Normal"], 11), font(st["Title"], 20, True), font(st["Heading 1"], 14, True), font(st["Caption"], 9, False, SUB)
    st["Normal"].paragraph_format.space_after, st["Normal"].paragraph_format.line_spacing = Pt(6), 1.15
    st["Heading 1"].paragraph_format.space_before, st["Heading 1"].paragraph_format.space_after = Pt(18), Pt(6)
    st["Title"].paragraph_format.space_after = Pt(8)
    for bdr in st["Title"].element.pPr.findall(qn("w:pBdr")):
        st["Title"].element.pPr.remove(bdr)
    doc.core_properties.title, doc.core_properties.author = "Pulse 핵심 결과", ""

    doc.add_paragraph("Pulse 핵심 결과", style="Title")
    doc.add_paragraph("Pulse는 구매할 고객과 약속을 어길 고객을 기존 점수보다 잘 가려냅니다. 이를 이용한 리워드 정책의 이득은 아직 입증되지 않았습니다. "
                      "합성 데이터로 얻은 결과이므로 실제 시장 효과로 해석하면 안 됩니다.")
    doc.add_heading("용어와 계산 기준", 1)
    for k, t in (("평가 데이터", "2026년 1월 5일~4월 30일로 학습하고, 5월 이후 제안 가운데 결과가 확정된 것으로 평가했습니다. 제안을 받은 시점의 Pulse를 사용했습니다."),
                 ("구매율", f"제안 후 30일(광고 14일) 안에 구매가 보고된 비율입니다. 제안 {P['n']:,}건 중 구매는 {int(x.dp.y_purchase.sum())}건입니다."),
                 ("성실이행률", f"보험·자동차 상담을 수락한 뒤 노쇼, 당일취소, 불성실 판정이 없는 비율입니다. 상담 {S['n']:,}건 중 불이행은 {int(x.ds.y_bad.sum())}건입니다."),
                 ("AUC", "산 고객이 사지 않은 고객보다 높은 점수를 받을 확률입니다. 성실이행도 같은 방식으로 계산합니다. 0.5면 무작위와 같습니다."),
                 ("95% CI", "추정의 불확실성을 나타내는 구간입니다. 마진 차이의 구간이 0을 포함하면 이득이 있다고 단정할 수 없습니다.")):
        q = doc.add_paragraph()
        q.paragraph_format.space_after = Pt(4)
        q.add_run(f"{k}: ").bold = True
        q.add_run(t)
    for title, img, cap, paras in sections:
        doc.add_heading(title, 1)
        p = doc.add_paragraph()
        p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_after = WD_ALIGN_PARAGRAPH.CENTER, True, Pt(3)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(str(OUT / img), width=Cm(14.5))._inline.docPr.set("descr", cap)
        c = doc.add_paragraph(cap, style="Caption")
        c.paragraph_format.keep_with_next = True
        for i, t in enumerate(paras):
            q = doc.add_paragraph(t)
            q.paragraph_format.keep_together, q.paragraph_format.keep_with_next = True, i < len(paras) - 1
    doc.settings.element.find(qn("w:zoom")).set(qn("w:percent"), "100")               # 기본 서식에 빠진 필수 속성
    doc.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x = compute()
    col = {"blue": BLUE, "orange": ORANGE}
    fig_bins(x)
    intervals([(n, [(col[c], v, lo, hi) for c, v, lo, hi, _ in pts]) for n, pts in (a[0] for a in x.aucs)], (.3, .8),
              [.3, .4, .5, .6, .7, .8], ["0.3", "0.4", "0.5\n(무작위)", "0.6", "0.7", "0.8"], .5, "예측력 비교 (AUC)", "2_auc_vs_v1.png", ["Pulse", "기존 점수(v1)"])
    fig_events(x)
    intervals([(n, [(BLUE if i == 0 else GRAY, x.mg.DR_diff[k], x.mg.DR_diff_lo[k], x.mg.DR_diff_hi[k])]) for i, (n, k, _) in enumerate(x.pol)],
              (-420, 1300), [-400, 0, 400, 800, 1200], ["-400원", "무작위", "+400원", "+800원", "+1,200원"], 0,
              "무작위 대비 제안당 마진 차이 (선은 95% CI)", "4_policy_margin.png")
    path = C.ROOT / "reports" / "pulse_figures.docx"
    document(x, path)
    print(path, *sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
