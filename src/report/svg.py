"""보고서용 정적 SVG 차트 (외부 라이브러리 없이, 마크마다 <title> 툴팁)."""
from __future__ import annotations

import html

BLUE, ORANGE, GRAY, LIGHT = "#257de0", "#f47230", "#9a9a9a", "#d9d9d9"
TEXT, TEXT2, GRID = "#191919", "#666666", "#ececec"
FONT = "font-family='Pretendard, -apple-system, Segoe UI, sans-serif'"


def _t(x, y, s, size=12, anchor="start", color=TEXT2, weight=400):
    return (f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' fill='{color}' "
            f"font-weight='{weight}' {FONT}>{html.escape(str(s))}</text>")


def _svg(w, h, body, label):
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='{html.escape(label)}' "
            f"style='max-width:{w}px'>{body}</svg>")


def dot_whisker(rows, title, xmin, xmax, ref=0.5, highlight=None, base=None, w=820, fmt="{:.3f}", left=190):
    """rows: [(label, est, lo, hi)]. 기준선(ref)과 강조 대상."""
    rh, right, top = 26, 30, 30
    h = top + rh * len(rows) + 34
    X = lambda v: left + (v - xmin) / (xmax - xmin) * (w - left - right)  # noqa: E731
    b = [_t(0, 16, title, 13, color=TEXT, weight=600)]
    for k in range(6):
        v = xmin + (xmax - xmin) * k / 5
        b.append(f"<line x1='{X(v):.1f}' x2='{X(v):.1f}' y1='{top - 6}' y2='{h - 28}' stroke='{GRID}'/>")
        b.append(_t(X(v), h - 12, fmt.format(v), 11, "middle"))
    b.append(f"<line x1='{X(ref):.1f}' x2='{X(ref):.1f}' y1='{top - 6}' y2='{h - 28}' stroke='{TEXT2}' "
             f"stroke-dasharray='3 3'/>")
    for i, (lab, est, lo, hi) in enumerate(rows):
        y = top + rh * i + rh / 2
        c = BLUE if lab == highlight else ORANGE if lab == base else GRAY
        wt = 600 if lab in (highlight, base) else 400
        b.append(_t(left - 10, y + 4, lab, 12, "end", TEXT if wt == 600 else TEXT2, wt))
        tip = f"{lab}: {fmt.format(est)} (95% CI {fmt.format(lo)}~{fmt.format(hi)})"
        b.append(f"<g><title>{html.escape(tip)}</title>"
                 f"<rect x='{left}' y='{y - rh / 2}' width='{w - left - right}' height='{rh}' fill='transparent'/>"
                 f"<line x1='{X(lo):.1f}' x2='{X(hi):.1f}' y1='{y}' y2='{y}' stroke='{c}' stroke-width='2'/>"
                 f"<circle cx='{X(est):.1f}' cy='{y}' r='5' fill='{c}' stroke='white' stroke-width='2'/></g>")
        b.append(_t(X(hi) + 6, y + 4, fmt.format(est), 11, color=TEXT2))
    return _svg(w, h, "".join(b), title)


def histogram_with_lines(draws, lines, title, w=560, h=240, bins=30, pct=True):
    """무작위 추출 분포(회색 막대) + 후보별 수직선 lines=[(label, value, color)]."""
    import numpy as np
    lo = min(min(draws), *[v for _, v, _ in lines]) * 0.9
    hi = max(max(draws), *[v for _, v, _ in lines]) * 1.08
    cnt, edges = np.histogram(draws, bins=bins, range=(lo, hi))
    left, right, top, bot = 40, 20, 30, 40
    X = lambda v: left + (v - lo) / (hi - lo) * (w - left - right)  # noqa: E731
    Y = lambda c: h - bot - c / cnt.max() * (h - top - bot)  # noqa: E731
    b = [_t(0, 16, title, 13, color=TEXT, weight=600)]
    for c, e0, e1 in zip(cnt, edges[:-1], edges[1:]):
        if c:
            b.append(f"<rect x='{X(e0) + 1:.1f}' y='{Y(c):.1f}' width='{X(e1) - X(e0) - 2:.1f}' "
                     f"height='{h - bot - Y(c):.1f}' fill='{LIGHT}' rx='1'><title>무작위 추출 {c}회: "
                     f"{e0 * 100:.2f}~{e1 * 100:.2f}%</title></rect>")
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        b.append(_t(X(v), h - bot + 16, f"{v * 100:.1f}%" if pct else f"{v:.2f}", 11, "middle"))
    b.append(f"<line x1='{left}' x2='{w - right}' y1='{h - bot}' y2='{h - bot}' stroke='{TEXT2}'/>")
    for i, (lab, v, col) in enumerate(lines):
        b.append(f"<g><title>{html.escape(lab)}: {v * 100:.2f}%</title>"
                 f"<line x1='{X(v):.1f}' x2='{X(v):.1f}' y1='{top}' y2='{h - bot}' stroke='{col}' stroke-width='2'/>"
                 f"<rect x='{X(v) - 6:.1f}' y='{top}' width='12' height='{h - top - bot}' fill='transparent'/></g>")
        anchor = "end" if X(v) > w * 0.7 else "start"
        dx = -6 if anchor == "end" else 6
        b.append(_t(X(v) + dx, top + 12 + 16 * i, f"{lab} {v * 100:.2f}%", 12, anchor, TEXT, 600))
    b.append(_t(left, h - 6, "회색: 같은 수의 고객을 무작위로 1,000번 뽑았을 때의 구매율 분포", 11))
    return _svg(w, h, "".join(b), title)


def grouped_bars(cats, series, title, w=560, h=260, pct=True, ymax=None, note=None):
    """cats: x 범주, series: [(label, color, [values], [optional (lo,hi)])]"""
    left, right, top, bot = 44, 10, 46, 46
    ymax = ymax or max(max(v for v in s[2]) for s in series) * 1.2
    gw = (w - left - right) / len(cats)
    bw = min(34, (gw - 20) / len(series))
    Y = lambda v: h - bot - v / ymax * (h - top - bot)  # noqa: E731
    b = [_t(0, 16, title, 13, color=TEXT, weight=600)]
    for k in range(5):
        v = ymax * k / 4
        b.append(f"<line x1='{left}' x2='{w - right}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='{GRID}'/>")
        b.append(_t(left - 6, Y(v) + 4, f"{v * 100:.0f}%" if pct else f"{v:.2f}", 11, "end"))
    lx = left
    for lab, col, *_ in series:
        b.append(f"<rect x='{lx}' y='26' width='10' height='10' rx='2' fill='{col}'/>")
        b.append(_t(lx + 14, 35, lab, 11, color=TEXT))
        lx += 22 + 7.2 * len(lab) + 10
    for i, c in enumerate(cats):
        x0 = left + gw * i + (gw - bw * len(series) - 2 * (len(series) - 1)) / 2
        for j, (lab, col, vals, *ci) in enumerate(series):
            v = vals[i]
            x = x0 + j * (bw + 2)
            tip = f"{c} · {lab}: {v * 100:.2f}%" if pct else f"{c} · {lab}: {v:.3f}"
            if ci and ci[0]:
                lo_, hi_ = ci[0][i]
                tip += f" (95% 범위 {lo_ * 100:.2f}~{hi_ * 100:.2f}%)"
            b.append(f"<g><title>{html.escape(tip)}</title><path d='M{x:.1f},{h - bot} V{Y(v) + 4:.1f} "
                     f"q0,-4 4,-4 h{bw - 8:.1f} q4,0 4,4 V{h - bot} Z' fill='{col}'/></g>")
            if ci and ci[0]:
                lo_, hi_ = ci[0][i]
                cx = x + bw / 2
                b.append(f"<line x1='{cx:.1f}' x2='{cx:.1f}' y1='{Y(lo_):.1f}' y2='{Y(hi_):.1f}' stroke='{TEXT}' "
                         f"stroke-width='1.2'/>")
            b.append(_t(x + bw / 2, Y(v) - 6 if not (ci and ci[0]) else Y(ci[0][i][1]) - 5,
                        f"{v * 100:.1f}%" if pct else f"{v:.2f}", 10, "middle", TEXT))
        b.append(_t(left + gw * i + gw / 2, h - bot + 18, c, 12, "middle", TEXT))
    b.append(f"<line x1='{left}' x2='{w - right}' y1='{h - bot}' y2='{h - bot}' stroke='{TEXT2}'/>")
    if note:
        b.append(_t(left, h - 6, note, 11))
    return _svg(w, h, "".join(b), title)


def lines_chart(xlabels, series, title, w=560, h=250, pct=True, note=None):
    """series: [(label, color, values)]"""
    left, right, top, bot = 44, 70, 30, 40
    ymax = max(max(s[2]) for s in series) * 1.15
    n = len(xlabels)
    X = lambda i: left + i / (n - 1) * (w - left - right)  # noqa: E731
    Y = lambda v: h - bot - v / ymax * (h - top - bot)  # noqa: E731
    b = [_t(0, 16, title, 13, color=TEXT, weight=600)]
    for k in range(5):
        v = ymax * k / 4
        b.append(f"<line x1='{left}' x2='{w - right}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='{GRID}'/>")
        b.append(_t(left - 6, Y(v) + 4, f"{v * 100:.1f}%" if pct else f"{v:.2f}", 11, "end"))
    for i, xl in enumerate(xlabels):
        b.append(_t(X(i), h - bot + 16, xl, 11, "middle"))
    for lab, col, vals in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        b.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2'/>")
        for i, v in enumerate(vals):
            b.append(f"<g><title>{html.escape(lab)} · {xlabels[i]}: {v * 100:.2f}%</title>"
                     f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='4' fill='{col}' stroke='white' stroke-width='2'/>"
                     f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='12' fill='transparent'/></g>")
        b.append(_t(X(n - 1) + 8, Y(vals[-1]) + 4, lab, 12, color=TEXT, weight=600))
    if note:
        b.append(_t(left, h - 4, note, 11))
    return _svg(w, h, "".join(b), title)


def diverging_pairs(rows, title, w=560, rng=30):
    """rows: [(label, v1, star)] 가로 막대 2개씩 (0 중심)."""
    rh, left, right, top = 40, 190, 30, 44
    h = top + rh * len(rows) + 20
    mid = left + (w - left - right) / 2
    S = lambda v: v / rng * (w - left - right) / 2  # noqa: E731
    b = [_t(0, 16, title, 13, color=TEXT, weight=600)]
    b.append(f"<rect x='{left}' y='24' width='10' height='10' rx='2' fill='{ORANGE}'/>" + _t(left + 14, 33, "운영 v1", 11, color=TEXT))
    b.append(f"<rect x='{left + 80}' y='24' width='10' height='10' rx='2' fill='{BLUE}'/>" + _t(left + 94, 33, "최종 Pulse", 11, color=TEXT))
    b.append(f"<line x1='{mid}' x2='{mid}' y1='{top - 4}' y2='{h - 14}' stroke='{TEXT2}'/>")
    for k in (-rng, -rng / 2, rng / 2, rng):
        b.append(f"<line x1='{mid + S(k):.1f}' x2='{mid + S(k):.1f}' y1='{top - 4}' y2='{h - 14}' stroke='{GRID}'/>")
        b.append(_t(mid + S(k), h - 2, f"{k:+.0f}", 10, "middle"))
    for i, (lab, a, s) in enumerate(rows):
        y = top + rh * i
        b.append(_t(left - 10, y + 20, lab, 12, "end", TEXT))
        for j, (v, col, nm) in enumerate([(a, ORANGE, "운영 v1"), (s, BLUE, "최종 Pulse")]):
            vv = max(-rng, min(rng, v))
            x = mid + min(0, S(vv))
            b.append(f"<g><title>{html.escape(lab)} · {nm}: {v:+.1f}점</title><rect x='{x:.1f}' y='{y + 4 + j * 15}' "
                     f"width='{abs(S(vv)):.1f}' height='13' rx='3' fill='{col}'/></g>")
            tx = mid + S(vv) + (5 if vv >= 0 else -5)
            b.append(_t(tx, y + 15 + j * 15, f"{v:+.1f}", 10, "start" if vv >= 0 else "end", TEXT))
    return _svg(w, h, "".join(b), title)
