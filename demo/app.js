/* Pulse 판매자 콘솔 데모 v0.2. 데이터 규격은 src/demo/build.py 상단 주석 참고.
   이 파일은 data/demo_data.js(window.DEMO_DATA)만 읽는다. 알고리즘 교체는 Python 쪽 어댑터에서.
   v0.2: 연속 시간 재생 (시간 커서가 흐르며 그래프·숫자·막대가 제자리에서 보간되고, 매칭 순위는 주 사이를 보간해 미끄러지듯 이동) */
(() => {
"use strict";
const D = window.DEMO_DATA;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const SECTOR_KO = { insurance: "보험", car: "자동차", ad: "광고" };
const ARMS = ["A", "B", "C"];
const ARM_KO = { A: "A 후하게", B: "B 보통", C: "C 짜게" };
const won = v => v == null ? "–" : Math.round(v).toLocaleString("ko-KR") + "원";
const pct = (v, d = 1) => v == null ? "–" : (v * 100).toFixed(d) + "%";
const fx = (v, d = 1) => v == null ? "–" : (+v).toFixed(d);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const lerp = (a, b, f) => a + (b - a) * f;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const easeOut = k => 1 - Math.pow(1 - k, 4);

// --------------------------------------------------------------- 아이콘 (같은 굵기의 선 아이콘)
const ICON = {
  start: '<circle cx="10" cy="10" r="3.5"/>',
  week: '<circle cx="10" cy="10" r="1.5"/>',
  offer: '<path d="M4 10h11M11 6l4 4-4 4"/>',
  accept: '<path d="M5 10.5l3 3 7-7"/>',
  adstart: '<path d="M7 5.5l8 4.5-8 4.5z"/>',
  decline: '<path d="M6 6l8 8M14 6l-8 8"/>',
  expire: '<circle cx="10" cy="10" r="6"/><path d="M10 7v3.5l2 1.5"/>',
  complete: '<path d="M5 10.5l3 3 7-7"/>',
  noshow: '<path d="M10 5v6M10 14.5v.5"/>',
  cancel: '<path d="M5 10a5 5 0 1 0 1.5-3.5M5 4v3h3"/>',
  misconduct: '<path d="M10 4l6.5 11.5h-13zM10 9v3M10 14v.3"/>',
  purchase: '<path d="M4 7h12v8H4zM4 10h12M7 13h2"/>',
  review: '<path d="M10 4l1.8 3.8 4.2.5-3.1 2.9.8 4.1L10 13.3l-3.7 2 .8-4.1L4 8.3l4.2-.5z"/>',
  adabandon: '<path d="M7 5.5v9M13 5.5v9"/>',
};
const icon = (k, cls = "") => `<svg class="ico-svg ${cls}" viewBox="0 0 20 20" aria-hidden="true">${ICON[k] || ICON.week}</svg>`;

const EV = {
  start:      { ko: "최초 Pulse", cls: "offer" },
  week:       { ko: "주간 갱신", cls: "neutral" },
  offer:      { ko: "제안 받음", cls: "offer" },
  accept:     { ko: "상담 수락", cls: "neutral" },
  adstart:    { ko: "광고 시청 시작", cls: "neutral" },
  decline:    { ko: "제안 거절", cls: "neutral" },
  expire:     { ko: "제안 무응답", cls: "warn" },
  complete:   { ko: "완료", cls: "good" },
  noshow:     { ko: "노쇼", cls: "bad" },
  cancel:     { ko: "상담 취소", cls: "warn" },
  misconduct: { ko: "불성실 확정", cls: "bad" },
  purchase:   { ko: "구매 보고", cls: "good" },
  review:     { ko: "판매자 평가", cls: "neutral" },
  adabandon:  { ko: "광고 중도 이탈", cls: "warn" },
};
const MISC_KO = { reward_only_early_exit: "리워드만 받고 조기 이탈", false_profile_info: "가입 정보 불일치",
  ad_abuse_audit: "광고 비정상 시청", repeated_noshow: "노쇼 반복" };
const evCls = p => p.type === "review" ? (p.info.stars <= 2 ? "bad" : p.info.rel >= 0.5 ? "good" : "neutral") : (EV[p.type]?.cls || "neutral");

function evText(p) {
  const i = p.info || {};
  const sec = SECTOR_KO[i.sector] || "";
  switch (p.type) {
    case "offer": return `${sec} 제안 받음 (${i.seller}), ${i.arm}안 ${won(i.reward)}`;
    case "complete": return `${sec} ${i.sector === "ad" ? "광고 시청 완료" : "상담 완료"}, 리워드 ${won(i.paid)}`;
    case "review": return `판매자 평가 별 ${i.stars ?? "?"}개` + (i.rel != null ? ` (그 판매자 평균보다 ${i.rel > 0 ? "+" : ""}${i.rel})` : "");
    case "purchase": return `${sec} 구매 보고 ${won(i.amount)}`;
    case "cancel": return `${sec} 상담 ${i.same_day ? "당일 " : ""}취소`;
    case "misconduct": return `불성실 확정: ${MISC_KO[i.code] || i.code || ""}`;
    case "start": return "최초 Pulse";
    case "week": return "주간 갱신";
    default: return `${sec} ${EV[p.type]?.ko || p.type}`.trim();
  }
}

// --------------------------------------------------------------- 애니메이션 도구
// 값 하나를 부드럽게: 진행 중인 트윈은 새 목표로 이어서 바뀐다 (끊김 없음)
function smoothValue(render, ms = 420) {
  let cur = null, from = null, to = null, t0 = 0, raf = 0;
  const step = now => {
    const k = Math.min(1, (now - t0) / ms);
    cur = lerp(from, to, easeOut(k)); render(cur);
    raf = k < 1 ? requestAnimationFrame(step) : 0;
  };
  return {
    set(v, instant) {
      if (v == null) { cancelAnimationFrame(raf); raf = 0; cur = null; render(null); return; }
      if (instant || REDUCED || cur == null) { cancelAnimationFrame(raf); raf = 0; cur = to = v; render(v); return; }
      from = cur; to = v; t0 = performance.now();
      if (!raf) raf = requestAnimationFrame(step);
    },
    get value() { return cur; },
  };
}

// --------------------------------------------------------------- 판매자
const sellers = D.sellers;
const sellerById = Object.fromEntries(sellers.map(s => [s.id, s]));
function sellerLabel(s) {
  const pr = s.price ? (s.sector === "insurance" ? `, 월 ${Math.round(s.price / 1000)}천원` : `, ${won(s.price)}`) : "";
  return `${s.id} ${SECTOR_KO[s.sector]} ${s.product_line}${pr}`;
}
const sellerSel = $("#seller-select");
["insurance", "car", "ad"].forEach(sec => {
  const og = document.createElement("optgroup"); og.label = SECTOR_KO[sec];
  sellers.filter(s => s.sector === sec).forEach(s => og.append(new Option(sellerLabel(s), s.id)));
  sellerSel.append(og);
});
const state = { seller: sellers.find(s => s.sector === "insurance" && s.product_line === "건강·실손")?.id || sellers[0].id };
sellerSel.value = state.seller;
const mySeller = () => sellerById[state.seller];

$("#meta-line").textContent = `1월 5일부터 7월 5일까지의 로그. Pulse는 ${D.meta.pulse_model}, 리워드는 ${D.meta.policy}.`;
const PAGES = { customer: ["고객 Pulse 추적", "고객 한 명의 사건 기록을 시간순으로 재생하며 Pulse와 리워드가 어떻게 바뀌는지 봅니다."],
  match: ["매칭 순위", "내 상품에 맞는 고객 순위가 주마다 어떻게 바뀌는지 봅니다."],
  newseller: ["신규 판매자 추천", "판매 조건을 입력하면 비슷한 판매자의 성과를 바탕으로 맞는 고객을 추천합니다."] };
$("#foot").textContent = `데모 빌드 ${D.meta.built}. 모든 점수는 그 시각 직전까지 수집된 로그만으로 계산했습니다. ` +
  `매칭 후보는 전체 고객 ${D.meta.n_customers.toLocaleString()}명 중 표본 ${D.meta.pool_size.toLocaleString()}명입니다. ` +
  `가상 사건 결과는 7월 5일 현재 상태에 사건 하나를 더해 Pulse 모델과 정책을 다시 계산한 값입니다. 정보 구매는 흉내만 냅니다.`;

// --------------------------------------------------------------- 탭
function showTab(name) {
  $$(".tab").forEach(x => x.setAttribute("aria-selected", x.dataset.tab === name));
  $$(".panel").forEach(p => p.hidden = p.id !== "tab-" + name);
  $("#page-title").textContent = PAGES[name][0]; $("#page-desc").textContent = PAGES[name][1];
  if (name !== "customer") stopPlay();
  if (name !== "match") mStop();
  if (name === "match") mRender(true);
}
$$(".tab").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
$("#page-desc").textContent = PAGES.customer[1];

// =============================================================== 1. 고객 Pulse 추적 (연속 시간 재생)
const T0 = Date.parse("2026-01-05T00:00:00"), T1 = Date.parse("2026-07-06T00:00:00");
const DAY = 864e5;
const tms = s => Date.parse(s.replace(" ", "T") + ":00");
const C1 = { W: 900, H: 260, L: 34, R: 14, T: 10, B: 24 };
const xS = t => C1.L + (t - T0) / (T1 - T0) * (C1.W - C1.L - C1.R);
const xInv = x => T0 + (x - C1.L) / (C1.W - C1.L - C1.R) * (T1 - T0);
const yS = v => C1.T + (1 - v / 100) * (C1.H - C1.T - C1.B);
const svgNS = "http://www.w3.org/2000/svg";
const sv = (tag, attrs, parent) => { const e = document.createElementNS(svgNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.append(e); return e; };
const fmtT = t => { const d = new Date(t); return `${d.getMonth() + 1}월 ${d.getDate()}일 ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`; };

const cs = { tl: null, cur: T0, idx: -1, playing: false, raf: 0, speed: 8, whatif: null, showWeek: false, times: [] };
// Pulse 기온색: 0 찬 남색 → 50 중립 → 100 따뜻한 주황 (CSS --t0..--t4와 같은 값)
const TEMP = [[0, [29, 78, 137]], [25, [79, 134, 198]], [50, [180, 176, 165]], [75, [232, 138, 60]], [100, [196, 61, 14]]];
function tempRGB(v) {
  v = clamp(v ?? 50, 0, 100);
  let i = 0; while (i < TEMP.length - 2 && v > TEMP[i + 1][0]) i++;
  const [a, ca] = TEMP[i], [b, cb] = TEMP[i + 1], f = (v - a) / (b - a);
  return ca.map((c, j) => Math.round(c + (cb[j] - c) * f));
}
const tempColor = v => `rgb(${tempRGB(v).join(",")})`;
const pulseNum = smoothValue(v => {
  const el = $("#pulse-num"); el.textContent = v == null ? "–" : v.toFixed(1);
  if (cs.headDot) cs.headDot.style.fill = v == null ? "" : tempColor(v);
});
const fillVal = smoothValue(v => { $("#thermo-fill").style.clipPath = `inset(0 ${100 - clamp(v ?? 0, 0, 100)}% 0 0 round 5px)`; }, 420);
const pbuyVal = smoothValue(v => { $("#pbuy").textContent = pct(v, 2); });
const pbadVal = smoothValue(v => { $("#pbad").textContent = pct(v, 1); });

const cats = ["전체", ...new Set(D.timelines.map(t => t.category))];
cats.forEach(c => $("#cat-filter").append(new Option(c, c)));
$("#cat-filter").addEventListener("change", renderCustList);

function renderCustList() {
  const f = $("#cat-filter").value;
  const ul = $("#cust-items"); ul.innerHTML = "";
  D.timelines.filter(t => f === "전체" || t.category === f).forEach(t => {
    const li = document.createElement("li");
    li.className = "cust-item"; li.tabIndex = 0;
    li.setAttribute("aria-current", cs.tl === t);
    li.innerHTML = `<span class="cid">${esc(t.mask)}</span><span class="cat">${esc(t.category)}</span><span class="cp"><i style="background:${tempColor(t.now.pulse)}"></i>${fx(t.now.pulse, 0)}</span>`;
    const pick = () => { selectCustomer(t); $$(".cust-item").forEach(x => x.setAttribute("aria-current", x === li)); };
    li.addEventListener("click", pick);
    li.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    ul.append(li);
  });
}

const isStep = p => cs.showWeek || p.type !== "week";

function selectCustomer(t) {
  stopPlay();
  cs.tl = t; cs.whatif = null; cs.idx = -1;
  cs.times = t.points.map(p => tms(p.t));
  $("#cust-id").textContent = t.mask;
  $("#cust-cat").textContent = t.category;
  $("#first-pulse").textContent = fx(t.points[0].pulse);
  drawPulseChart(); drawEventLog(); drawWhatifBtns(); $("#whatif-note").textContent = "";
  pulseNum.set(null); fillVal.set(0, true);
  setCursor(cs.times[0], true);
}

function stepPath(pts, key) {
  let d = "";
  pts.forEach((p, i) => {
    const x = xS(tms(p.t)).toFixed(1), y = yS(p[key] ?? 50).toFixed(1);
    d += i ? `H${x}V${y}` : `M${x},${y}`;
  });
  return d + `H${xS(T1).toFixed(1)}`;
}

function drawPulseChart() {
  const svg = $("#pulse-chart"); svg.innerHTML = "";
  const pts = cs.tl.points;
  sv("rect", { class: "band", x: C1.L, y: yS(100), width: C1.W - C1.L - C1.R, height: yS(65) - yS(100) }, svg);
  sv("rect", { class: "band cold", x: C1.L, y: yS(38), width: C1.W - C1.L - C1.R, height: yS(0) - yS(38) }, svg);
  [0, 38, 65, 100].forEach(v => {
    sv("line", { class: "grid", x1: C1.L, x2: C1.W - C1.R, y1: yS(v), y2: yS(v) }, svg);
    sv("text", { x: C1.L - 6, y: yS(v) + 4, "text-anchor": "end" }, svg).textContent = v;
  });
  ["2월", "3월", "4월", "5월", "6월", "7월"].forEach((l, i) => {
    const x = xS(Date.parse(`2026-0${i + 2}-01T00:00:00`));
    sv("line", { class: "grid", x1: x, x2: x, y1: C1.T, y2: C1.H - C1.B }, svg);
    sv("text", { x: x + 4, y: C1.H - 8 }, svg).textContent = l;
  });
  sv("text", { x: C1.W - C1.R - 4, y: yS(65) - 6, "text-anchor": "end", class: "band-label" }, svg).textContent = "상위 구간";
  sv("text", { x: C1.W - C1.R - 4, y: yS(0) - 6, "text-anchor": "end", class: "band-label cold" }, svg).textContent = "하위 구간";
  const defs = sv("defs", {}, svg);
  const tg = sv("linearGradient", { id: "tempGrad", gradientUnits: "userSpaceOnUse", x1: 0, x2: 0, y1: yS(0), y2: yS(100) }, defs);
  TEMP.forEach(([v]) => sv("stop", { offset: v + "%", "stop-color": tempColor(v) }, tg));
  const cp = sv("clipPath", { id: "past" }, defs);
  cs.clip = sv("rect", { x: 0, y: 0, width: 0, height: C1.H }, cp);
  const lineP = stepPath(pts, "pulse");
  sv("path", { class: "pulse-line future", d: lineP }, svg);
  const g = sv("g", { "clip-path": "url(#past)" }, svg);
  sv("path", { class: "pulse-area", d: `${lineP}V${yS(0)}H${xS(tms(pts[0].t))}Z` }, g);
  const v1pts = pts.filter(p => p.v1 != null);
  if (v1pts.length) sv("path", { class: "v1-line", d: stepPath(v1pts, "v1") }, g);
  sv("path", { class: "pulse-line", d: lineP }, g);
  cs.playhead = sv("g", { class: "playhead" }, svg);
  sv("line", { x1: 0, x2: 0, y1: C1.T, y2: C1.H - C1.B }, cs.playhead);
  cs.marks = pts.map((p, i) => {
    if (!isStep(p)) return null;
    const small = p.type === "week" || ["offer", "accept", "adstart", "decline"].includes(p.type);
    const m = sv("circle", { class: `ev ${evCls(p)} future`, cx: xS(tms(p.t)), cy: yS(p.pulse), r: p.type === "week" ? 2.5 : small ? 4 : 6.5 }, svg);
    m.addEventListener("mouseenter", e => showTT(e, `<b>${esc(fmtT(tms(p.t)))}</b><br>${esc(evText(p))}<br>Pulse ${fx(p.pulse)}`));
    m.addEventListener("mouseleave", hideTT);
    m.addEventListener("click", e => { e.stopPropagation(); stopPlay(); clearWhatif(); glideTo(tms(p.t)); });
    return m;
  });
  cs.headDot = sv("circle", { r: 5.5, cx: 0, cy: 0, class: "head-dot" }, svg);
  cs.ghost = sv("g", { class: "ghost" }, svg);
  // 끌어서 시점 이동
  let dragging = false;
  const toT = e => { const r = svg.getBoundingClientRect(); return clamp(xInv((e.clientX - r.left) / r.width * C1.W), cs.times[0], T1 - DAY / 2); };
  svg.onpointerdown = e => { if (e.target.classList.contains("ev")) return; dragging = true; svg.setPointerCapture(e.pointerId); stopPlay(); clearWhatif(); setCursor(toT(e)); };
  svg.onpointermove = e => { if (dragging) setCursor(toT(e)); };
  svg.onpointerup = svg.onpointercancel = () => { dragging = false; };
  drawRewardChart();
}

function drawRewardChart() {
  const svg = $("#reward-chart"); svg.innerHTML = "";
  const sec = mySeller().sector, pts = cs.tl.points, H = 120, B = 20, T = 8;
  const vals = pts.map(p => p.now[sec].e);
  const mx = Math.max(...vals, 1) * 1.2;
  const y = v => T + (1 - v / mx) * (H - T - B);
  [0, mx / 2].forEach(v => { sv("line", { class: "grid", x1: C1.L, x2: C1.W - C1.R, y1: y(v), y2: y(v) }, svg);
    sv("text", { x: C1.L - 6, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = v >= 1000 ? Math.round(v / 1000) + "천" : Math.round(v); });
  let d = "";
  pts.forEach((p, i) => { const x = xS(tms(p.t)); d += i ? `H${x}V${y(vals[i])}` : `M${x},${y(vals[i])}`; });
  d += `H${xS(T1)}`;
  sv("path", { class: "rw-line future", d }, svg);
  const defs = sv("defs", {}, svg); const cp = sv("clipPath", { id: "past2" }, defs);
  cs.clip2 = sv("rect", { x: 0, y: 0, width: 0, height: H }, cp);
  sv("path", { class: "rw-area", d: `${d}V${y(0)}H${xS(tms(pts[0].t))}Z`, "clip-path": "url(#past2)" }, svg);
  sv("path", { class: "rw-line", d, "clip-path": "url(#past2)" }, svg);
  cs.rwY = y; cs.rwVals = vals;
  cs.rwDot = sv("circle", { r: 4, class: "head-dot dark", cx: 0, cy: 0 }, svg);
  cs.rwGhost = sv("circle", { class: "ghost-pt", r: 5, cx: -20, cy: 0, visibility: "hidden" }, svg);
  const rep = D.meta.rep_condition[sec];
  $("#reward-title").textContent = `지금 ${SECTOR_KO[sec]} 제안을 보내면 정책이 줄 리워드 (기대값, ${rep[0]} 정가 ${won(rep[1])})`;
}

// 시간 커서: 매 프레임 호출. 그래프는 연속으로, 사건 정보는 커서가 사건을 지날 때 갱신
function idxAt(t) { let lo = 0, hi = cs.times.length - 1, r = 0; while (lo <= hi) { const m = (lo + hi) >> 1; if (cs.times[m] <= t) { r = m; lo = m + 1; } else hi = m - 1; } return r; }
function setCursor(t, instant) {
  cs.cur = t;
  const x = xS(t), i = idxAt(t);
  cs.clip.setAttribute("width", x); cs.clip2.setAttribute("width", x);
  cs.playhead.setAttribute("transform", `translate(${x},0)`);
  if (!cs.whatif) $("#cur-time").textContent = fmtT(t);
  if (i !== cs.idx) onPoint(i, instant);
  cs.headDot.setAttribute("cx", x); cs.headDot.setAttribute("cy", yS(pulseNum.value ?? cs.tl.points[i].pulse));
  cs.rwDot.setAttribute("cx", x); cs.rwDot.setAttribute("cy", cs.rwY(cs.rwVals[i]));
}
// 머리 점은 숫자 트윈을 따라 세로로 미끄러짐
(function headFollow() {
  const f = () => { if (cs.tl && cs.headDot && pulseNum.value != null && !cs.whatif) cs.headDot.setAttribute("cy", yS(pulseNum.value)); requestAnimationFrame(f); };
  requestAnimationFrame(f);
})();
function onPoint(i, instant) {
  const pts = cs.tl.points, p = pts[i], prevIdx = cs.idx;
  const forward = prevIdx >= 0 && i > prevIdx;
  cs.idx = i;
  pulseNum.set(p.pulse, instant); fillVal.set(p.pulse, instant);
  pbuyVal.set(p.p_buy, instant); pbadVal.set(p.p_bad, instant);
  cs.marks.forEach((m, j) => m && m.classList.toggle("future", j > i));
  if (forward && !instant) {
    for (let j = prevIdx + 1; j <= i; j++) { const m = cs.marks[j]; if (m) { m.classList.remove("hit"); void m.getBBox(); m.classList.add("hit"); } }
    showDelta(p.pulse - pts[prevIdx].pulse);
  } else showDelta(null);
  drawDrivers(p.drivers);
  drawArms(p);
  let li = null;
  for (let j = i; j >= 0 && !li; j--) li = $(`#event-log li[data-i="${j}"]`);
  $$("#event-log li").forEach(x => { const j = +x.dataset.i; x.classList.toggle("past", j <= i); x.classList.toggle("cur", x === li); });
  if (li) { const box = $("#event-log"); const top = li.offsetTop - box.clientHeight / 2 + li.clientHeight / 2; box.scrollTo({ top, behavior: REDUCED || instant ? "auto" : "smooth" }); }
  const steps = pts.filter(isStep).length, done = pts.slice(0, i + 1).filter(isStep).length;
  $("#player-pos").textContent = `사건 ${done} / ${steps}`;
  hideGhost();
}
function showDelta(d) {
  const chip = $("#delta-chip");
  if (d == null || Math.abs(d) < 0.05) { chip.classList.remove("show"); return; }
  chip.textContent = (d > 0 ? "+" : "−") + Math.abs(d).toFixed(1);
  chip.className = "delta-chip " + (d > 0 ? "up" : "down");
  void chip.offsetWidth; chip.classList.add("show");
}

function drawEventLog() {
  const ol = $("#event-log"); ol.innerHTML = "";
  const pts = cs.tl.points;
  let last = pts[0].pulse;
  pts.forEach((p, i) => {
    const d = p.pulse - last; last = p.pulse;
    if (!isStep(p)) return;
    const li = document.createElement("li"); li.dataset.i = i; li.tabIndex = 0;
    const c = evCls(p);
    li.innerHTML = `<span class="ico ${c}">${icon(p.type)}</span><span class="what"><span class="when">${esc(fmtT(tms(p.t)))}</span>${esc(evText(p))}</span>` +
      `<span class="d ${d > 0.05 ? "up" : d < -0.05 ? "down" : ""}">${i && Math.abs(d) >= 0.05 ? (d > 0 ? "+" : "−") + Math.abs(d).toFixed(1) : ""}</span>`;
    const go = () => { stopPlay(); clearWhatif(); glideTo(tms(p.t)); };
    li.addEventListener("click", go);
    li.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
    ol.append(li);
  });
}

// 요인 막대: 행을 다시 만들지 않고 제자리에서 길이·순서만 바꿈
const drvRows = new Map();
function drawDrivers(drv) {
  const box = $("#drivers");
  const mx = Math.max(0.5, ...drv.map(d => Math.abs(d[1])));
  const keep = new Set(drv.map(d => d[0]));
  drvRows.forEach((row, k) => {
    if (keep.has(k)) return;
    row.classList.add("out"); row.querySelector(".drv-bar").style.transform = "scaleX(0)";
    drvRows.delete(k); setTimeout(() => row.remove(), 140);
  });
  drv.forEach(([k, v], i) => {
    let row = drvRows.get(k);
    if (!row) {
      row = document.createElement("div"); row.className = "drv entering";
      row.innerHTML = `<span class="k">${esc(k)}</span><span class="drv-track"><span class="drv-bar"></span></span><span class="v"></span>`;
      row.style.transition = "none"; row.style.transform = `translateY(${i * 28}px)`;
      box.append(row); drvRows.set(k, row);
      setTimeout(() => { row.style.transition = ""; row.classList.remove("entering"); }, 130);
    }
    row.classList.remove("out");
    const bar = row.querySelector(".drv-bar");
    bar.className = "drv-bar " + (v > 0 ? "pos" : "neg");
    requestAnimationFrame(() => { bar.style.transform = `scaleX(${Math.abs(v) / mx})`; });
    row.querySelector(".v").textContent = (v > 0 ? "+" : "−") + Math.abs(v).toFixed(2);
    row.style.transform = `translateY(${i * 28}px)`;
  });
  box.style.height = Math.max(1, drv.length) * 28 + "px";
  $("#drivers-empty").hidden = drv.length > 0;
}

// 정책 막대: 한 번 만들고 값만 보간
const armVals = {};
(function buildArms() {
  const box = $("#arm-bars");
  box.innerHTML = ARMS.map(a => `<div class="arm"><span class="arm-k arm-${a}">${ARM_KO[a]}</span>` +
    `<span class="arm-track"><span class="arm-fill arm-${a}"></span></span><span class="amt" id="amt-${a}"></span></div>`).join("") +
    `<div class="exp-reward"><span id="exp-label">기대 리워드</span><b id="exp-val">–</b></div><p class="hint" id="arm-actual"></p>`;
  ARMS.forEach(a => {
    const fill = $(`.arm-fill.arm-${a}`, box);
    armVals[a] = smoothValue(v => { fill.style.transform = `scaleX(${v ?? 0})`; }, 380);
  });
  armVals.e = smoothValue(v => { $("#exp-val").textContent = won(v); }, 380);
})();
function setArms(pack, label, actual) {
  ARMS.forEach((a, j) => { armVals[a].set(pack.p[j]); $(`#amt-${a}`).textContent = `${(pack.p[j] * 100).toFixed(0)}%, ${won(pack.r[j])}`; });
  armVals.e.set(pack.e);
  $("#exp-label").textContent = label;
  $("#arm-actual").innerHTML = actual || "";
}
function drawArms(p, pack) {
  const sec = mySeller().sector;
  if (pack) {
    $("#policy-hint").textContent = `가상 사건 뒤 ${SECTOR_KO[sec]} 제안을 보낼 때 정책이 고르는 확률`;
    setArms(pack, "기대 리워드");
  } else if (p.type === "offer" && p.policy) {
    const i = p.info;
    $("#policy-hint").textContent = `실제로 받은 ${SECTOR_KO[i.sector]} 제안 (${i.seller}). 그 순간 Pulse ${fx(p.pulse_before)} 기준 최종 정책의 확률`;
    setArms(p.policy, "최종 정책의 기대 리워드", `로그에서는 무작위로 <b>${esc(i.arm)}안</b>이 배정되어 ${won(i.reward)}을 안내했습니다.`);
  } else {
    $("#policy-hint").textContent = `지금 내 상품(${SECTOR_KO[sec]}) 제안을 보낸다면 최종 정책이 고르는 확률`;
    setArms(p.now[sec], "기대 리워드");
  }
}

// 재생 루프
function setPlayBtn(btn, playing, label) { btn.classList.toggle("is-playing", playing); btn.querySelector("span").textContent = label; }
function stopPlay() { cs.playing = false; cancelAnimationFrame(cs.raf); cs.raf = 0; setPlayBtn($("#btn-play"), false, "재생"); }
function playLoop() {
  let last = performance.now();
  const frame = now => {
    if (!cs.playing) return;
    const dt = Math.min(64, now - last); last = now;
    const t = cs.cur + dt / 1000 * cs.speed * DAY;
    if (t >= T1 - DAY / 2) { setCursor(T1 - DAY / 2); stopPlay(); return; }
    setCursor(t);
    cs.raf = requestAnimationFrame(frame);
  };
  cs.raf = requestAnimationFrame(frame);
}
let glideRaf = 0;
function glideTo(t) {
  cancelAnimationFrame(glideRaf);
  if (REDUCED) { setCursor(t); return; }
  const from = cs.cur, t0 = performance.now(), dur = clamp(Math.abs(t - from) / DAY * 25, 250, 700);
  const step = now => { const k = Math.min(1, (now - t0) / dur); setCursor(lerp(from, t, easeOut(k))); if (k < 1) glideRaf = requestAnimationFrame(step); };
  glideRaf = requestAnimationFrame(step);
}
$("#btn-play").addEventListener("click", () => {
  if (cs.playing) { stopPlay(); return; }
  clearWhatif();
  if (cs.cur >= T1 - DAY) setCursor(cs.times[0], true);
  cs.playing = true; setPlayBtn($("#btn-play"), true, "일시정지"); playLoop();
});
$("#btn-step").addEventListener("click", () => {
  stopPlay(); clearWhatif();
  const n = cs.tl.points.findIndex((p, j) => j > cs.idx && isStep(p));
  if (n >= 0) glideTo(cs.times[n]);
});
$("#btn-reset").addEventListener("click", () => { stopPlay(); clearWhatif(); glideTo(cs.times[0]); });
$$(".seg button").forEach(b => b.addEventListener("click", () => {
  $$(".seg button").forEach(x => x.setAttribute("aria-checked", x === b)); cs.speed = +b.dataset.speed;
}));
$("#show-week").addEventListener("change", e => { cs.showWeek = e.target.checked; const t = cs.cur; drawPulseChart(); drawEventLog(); cs.idx = -1; setCursor(t, true); });

// 가상 사건
function drawWhatifBtns() {
  const box = $("#whatif-btns"); box.innerHTML = "";
  Object.entries(D.meta.whatif).forEach(([k, label]) => {
    const b = document.createElement("button"); b.dataset.k = k; b.textContent = label.replace(/ \(.*\)/, "");
    b.title = label; b.setAttribute("aria-pressed", "false");
    b.classList.add(["noshow", "misconduct", "low_review"].includes(k) ? "neg" : "pos");
    b.addEventListener("click", () => applyWhatif(cs.whatif === k ? null : k));
    box.append(b);
  });
}
function syncWhatifBtns() { $$("#whatif-btns button").forEach(b => b.setAttribute("aria-pressed", b.dataset.k === cs.whatif)); }
function hideGhost() { if (cs.ghost) cs.ghost.classList.remove("show"); if (cs.rwGhost) cs.rwGhost.setAttribute("visibility", "hidden"); $("#thermo-ghost").classList.remove("show"); }
function clearWhatif() {
  if (!cs.whatif) return;
  cs.whatif = null; syncWhatifBtns(); $("#whatif-note").textContent = "";
  const i = cs.idx; cs.idx = -1; onPoint(i); $("#cur-time").textContent = fmtT(cs.cur);
}
function applyWhatif(k) {
  stopPlay();
  if (!k) { clearWhatif(); return; }
  const end = T1 - DAY / 2;
  const go = () => {
    cs.whatif = k; syncWhatifBtns();
    const base = cs.tl.now, w = cs.tl.whatif[k], sec = mySeller().sector;
    pulseNum.set(w.pulse); fillVal.set(w.pulse); pbuyVal.set(w.p_buy); pbadVal.set(w.p_bad);
    showDelta(w.pulse - base.pulse);
    $("#cur-time").textContent = "7월 5일 현재, 가상 사건 반영";
    drawDrivers(w.drivers);
    drawArms(null, w.now[sec]);
    const x0 = xS(cs.times[cs.times.length - 1]), x = xS(T1) - 6;
    cs.ghost.innerHTML = "";
    sv("path", { d: `M${x0},${yS(base.pulse)}H${x - 18}V${yS(w.pulse)}H${x}`, class: "ghost-line" }, cs.ghost);
    sv("circle", { class: "ghost-pt", cx: x, cy: yS(w.pulse), r: 7 }, cs.ghost);
    cs.ghost.classList.remove("show"); void cs.ghost.getBBox(); cs.ghost.classList.add("show");
    cs.rwGhost.setAttribute("visibility", "visible"); cs.rwGhost.setAttribute("cx", x); cs.rwGhost.setAttribute("cy", cs.rwY(w.now[sec].e));
    const g = $("#thermo-ghost"); g.style.left = base.pulse + "%"; g.classList.add("show");
    const dv1 = (w.v1 ?? 0) - (base.v1 ?? 0);
    $("#whatif-note").innerHTML = `${esc(D.meta.whatif[k])}: Pulse ${fx(base.pulse)}에서 <b>${fx(w.pulse)}</b>, ` +
      `기대 리워드 ${won(base.rewards[sec].e)}에서 <b>${won(w.now[sec].e)}</b>. 운영 v1 점수도 규칙대로 ${dv1 > 0 ? "+" : ""}${fx(dv1, 0)}점 반영됐습니다.`;
  };
  if (cs.cur < end - DAY) { cs.whatif = null; syncWhatifBtns(); glideTo(end); setTimeout(go, REDUCED ? 0 : 720); } else go();
}

// tooltip
const tt = $("#tt");
function showTT(e, html) {
  const r = $(".chart-card").getBoundingClientRect();
  tt.innerHTML = html; tt.classList.add("show");
  tt.style.left = Math.min(e.clientX - r.left + 12, r.width - 270) + "px"; tt.style.top = (e.clientY - r.top + 12) + "px";
}
function hideTT() { tt.classList.remove("show"); }

// =============================================================== 매칭: 적합도 엔진 (기존·신규 판매자 공통)
const FEATS = D.meta.bin_feats, FKO = D.meta.feat_ko;
const POP = D.pop, A_SMOOTH = 20;
function sellerSim(a, b) {
  if (a.sector !== b.sector) return 0;
  let s = 1;
  if (a.product_line === b.product_line) s += 2;
  if (a.price && b.price) s += Math.exp(-Math.abs(Math.log(a.price / b.price)) * 1.5);
  const lo = Math.max(a.age_min, b.age_min), hi = Math.min(a.age_max, b.age_max);
  s += Math.max(0, hi - lo) / (Math.max(a.age_max, b.age_max) - Math.min(a.age_min, b.age_min));
  if (a.sector === "ad" && a.gender === b.gender) s += 0.5;
  return s;
}
function neighbors(spec, k = 5) {
  return sellers.filter(s => s.id !== spec.id && s.sector === spec.sector)
    .map(s => ({ s, sim: sellerSim(spec, s) })).sort((x, y) => y.sim - x.sim).slice(0, k);
}
function profileIdx(w) { let k = -1; D.meta.profile_cut_w.forEach((cw, j) => { if (w >= cw) k = j; }); return k; }
const blendCache = new Map();
function blendProfile(spec, k) {
  const key = (spec.id || JSON.stringify(spec)) + "|" + k;
  if (blendCache.has(key)) return blendCache.get(key);
  const src = [];
  if (k >= 0) {
    const nb = neighbors(spec);
    const tot = nb.reduce((a, x) => a + x.sim, 0) || 1;
    const own = spec.id && sellerById[spec.id] ? sellerById[spec.id].profiles[k] : null;
    const ownW = own && own.W > 0 ? 0.5 : 0;
    if (ownW) src.push([own, ownW]);
    nb.forEach(x => { const p = x.s.profiles[k]; if (p && p.W > 0) src.push([p, (1 - ownW) * x.sim / tot]); });
  }
  const freq = {}; let Weff = 0;
  src.forEach(([p, w]) => {
    Weff += w * p.W;
    for (const f in p.bins) { freq[f] = freq[f] || {}; for (const b in p.bins[f]) freq[f][b] = (freq[f][b] || 0) + w * p.bins[f][b] / p.W; }
  });
  const res = { freq, W: Weff };
  blendCache.set(key, res); return res;
}
function lift(prof, f, b) {
  const p = (POP.bins[f]?.[b] || 0.5) / POP.W;
  const c = (prof.freq[f]?.[b] || 0) * prof.W;
  return Math.log((c + A_SMOOTH * p) / (prof.W + A_SMOOTH)) - Math.log(p);
}
function fitOf(c, spec, prof) {
  const parts = [];
  if (prof.W <= 0) return { raw: 0, parts };
  let raw = 0;
  FEATS.forEach((f, j) => { const v = lift(prof, f, c.bins[j]); raw += v; parts.push([FKO[f], c.bins[j], v]); });
  if (c.tags.length) {
    const v = c.tags.reduce((a, t) => a + lift(prof, "tags", t), 0) / Math.sqrt(c.tags.length);
    raw += v; parts.push([FKO.tags, c.tags.join(", "), v]);
  }
  if (spec.sector !== "ad" && spec.mbti && c.mbti && D.mbti_compat[spec.mbti]) {
    const v = (D.mbti_compat[spec.mbti][c.mbti] - 75) / 25 * 0.3;
    raw += v; parts.push(["상담사 MBTI 궁합", `${spec.mbti}와 ${c.mbti}`, v]);
  }
  return { raw, parts };
}
function eligible(c, spec, w) {
  if (c.known_w > w || c.pulse_w[w] == null) return "미가입";
  if (c.susp_w != null && c.susp_w <= w) return "이용 정지";
  if (spec.sector !== "ad" && c.rewarded_w[spec.sector] != null && c.rewarded_w[spec.sector] < w) return "이 섹터 보상 완료";
  if (c.age == null || c.age < spec.age_min || c.age > spec.age_max) return "타깃 연령 밖";
  if (spec.sector === "ad" && spec.gender !== "ALL" && c.bins[1] !== spec.gender) return "타깃 성별 밖";
  return null;
}
function rankAt(spec, w, weight, overrides = {}) {
  const prof = blendProfile(spec, profileIdx(w));
  const rows = [];
  D.pool.forEach(c => {
    if (eligible(c, spec, w)) return;
    const fit = fitOf(c, spec, prof);
    rows.push({ c, pulse: overrides[c.id] ?? c.pulse_w[w], fitRaw: fit.raw, parts: fit.parts });
  });
  const sorted = rows.map(r => r.fitRaw).sort((a, b) => a - b);
  const n = sorted.length;
  rows.forEach(r => {
    let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < r.fitRaw) lo = m + 1; else hi = m; }
    r.fit = prof.W > 0 ? 100 * lo / Math.max(1, n - 1) : 50;
    r.score = weight * r.pulse + (1 - weight) * r.fit;
  });
  rows.sort((a, b) => b.score - a.score);
  rows.forEach((r, i) => r.rank = i + 1);
  const byId = new Map(rows.map(r => [r.c.id, r]));
  return { rows, prof, byId };
}

// --------------------------------------------------------------- 순위판: 행을 유지하며 스프링처럼 미끄러지게
class RankBoard {
  constructor(el, topN, onPick) { this.el = el; this.topN = topN; this.rows = new Map(); this.onPick = onPick; this.raf = 0; this.ROWH = 48; this.sel = null; }
  _make(id) {
    const el = document.createElement("div"); el.className = "rank-row"; el.tabIndex = 0;
    el.innerHTML = `<span class="rk"><b></b><i class="mv"></i></span><span class="who"><b></b><small></small></span>` +
      `<span class="score-cell"><span class="score-track"><span class="score-p"></span><span class="score-f"></span></span><span class="score-num"></span></span>` +
      `<span class="num c-pulse"></span><span class="num c-fit"></span><span class="evchips"></span>`;
    if (this.onPick) {
      el.addEventListener("click", () => this.onPick(id));
      el.addEventListener("keydown", e => { if (e.key === "Enter") this.onPick(id); });
    } else el.tabIndex = -1;
    this.el.append(el);
    const q = s => el.querySelector(s);
    const r = { el, y: 0, op: 0, target: 0, opT: 0,
      rk: q(".rk b"), mv: q(".mv"), name: q(".who b"), sub: q(".who small"), sp: q(".score-p"), sf: q(".score-f"),
      sn: q(".score-num"), cp: q(".c-pulse"), cf: q(".c-fit"), ev: q(".evchips") };
    this.rows.set(id, r); return r;
  }
  // items: 정렬된 [{id, name, sub, score, sp, sf, pulse, fit, mv, chips, chipsKey}]
  update(items, instant) {
    this.el.style.height = this.topN * this.ROWH + "px";
    const seen = new Set();
    items.slice(0, this.topN + 2).forEach((it, i) => {
      seen.add(it.id);
      const r = this.rows.get(it.id) || this._make(it.id);
      const inTop = i < this.topN;
      if (inTop) {
        r.target = i * this.ROWH; r.opT = 1;
        if (r.op < 0.05) r.y = r.target;            // 새로 들어오는 행은 제자리에서 나타남
      } else r.opT = 0;                             // 빠지는 행은 제자리에서 사라짐
      if (instant) { r.y = r.target; r.op = r.opT; }
      r.rk.textContent = i + 1;
      r.mv.className = "mv " + (it.mv?.cls || ""); r.mv.textContent = it.mv?.t || "";
      r.name.textContent = it.name; r.sub.textContent = it.sub;
      r.sp.style.width = it.sp + "%"; r.sf.style.width = it.sf + "%";
      r.sn.textContent = it.score.toFixed(1); r.cp.innerHTML = `<i style="background:${tempColor(it.pulse)}"></i>${fx(it.pulse, 0)}`; r.cf.textContent = fx(it.fit, 0);
      if (r.chipsKey !== it.chipsKey) { r.ev.innerHTML = it.chips || ""; r.chipsKey = it.chipsKey; }
      r.el.classList.toggle("sel", this.sel === it.id);
      r.el.style.zIndex = !inTop ? 1 : it.id === this.sel ? 4 : it.up ? 3 : 2;
    });
    this.rows.forEach((r, id) => { if (!seen.has(id)) { r.opT = 0; r.el.style.zIndex = 1; } });
    this._kick(instant);
  }
  _kick(instant) {
    if (this.raf) return;
    let last = performance.now();
    const frame = now => {
      const dt = Math.min(48, now - last) / 1000; last = now;
      const k = REDUCED ? 1 : 1 - Math.exp(-dt * 9);
      let moving = false;
      this.rows.forEach((r, id) => {
        r.y += (r.target - r.y) * k; r.op += (r.opT - r.op) * Math.min(1, k * (r.opT ? 1.2 : 2.2));
        if (Math.abs(r.target - r.y) > 0.3 || Math.abs(r.opT - r.op) > 0.01) moving = true; else { r.y = r.target; r.op = r.opT; }
        r.el.style.transform = `translateY(${r.y.toFixed(2)}px)`; r.el.style.opacity = r.op.toFixed(3);
        if (r.opT === 0 && r.op < 0.02) { r.el.remove(); this.rows.delete(id); }
      });
      this.raf = moving ? requestAnimationFrame(frame) : 0;
    };
    if (instant) frame(last + 1000); else this.raf = requestAnimationFrame(frame);
  }
  clear() { cancelAnimationFrame(this.raf); this.raf = 0; this.rows.forEach(r => r.el.remove()); this.rows.clear(); }
}

// =============================================================== 2. 매칭 순위 변화 (주 사이 연속 보간)
const NW = D.meta.weeks.length, TOPN = 12;
const ms = { pos: NW - 1, playing: false, raf: 0, overrides: {}, prevOv: {}, wiF: 1, sel: null, bought: {}, cache: new Map(), lastW: -1 };
const mBoard = new RankBoard($("#rank-list"), TOPN, id => { ms.sel = id; mBoard.sel = id; ms.lastW = -1; mRender(); });
$("#m-week").max = NW - 1; $("#m-week").value = NW - 1;
const weekLabel = w => { const [m, d] = D.meta.weeks[w].split("/"); return `${+m}월 ${+d}일 주` + (w === NW - 1 ? " (현재)" : ""); };
const EVK = { complete: ["상담 완료", "good"], purchase: ["구매", "good"], good_review: ["호평", "good"],
  noshow: ["노쇼", "bad"], misconduct: ["불성실", "bad"], low_review: ["혹평", "bad"], cancel: ["당일 취소", "warn"], expire: ["무응답", "warn"] };
const weight = () => +$("#m-weight").value / 100;
const ovPulse = ov => Object.fromEntries(Object.entries(ov).map(([id, k]) => [id, D.pool.find(c => c.id === id).whatif[k]]));
function mRanks(w, ov) {
  const key = `${state.seller}|${weight()}|${w}|${JSON.stringify(ov || {})}`;
  if (!ms.cache.has(key)) { if (ms.cache.size > 80) ms.cache.clear(); ms.cache.set(key, rankAt(mySeller(), w, weight(), ov ? ovPulse(ov) : {})); }
  return ms.cache.get(key);
}
// 위치 pos(실수 주)에서 두 주의 점수를 보간해 순위판 항목을 만듦
function mItems(pos) {
  const last = NW - 1, w0 = Math.min(last, Math.floor(pos)), w1 = Math.min(last, w0 + 1), f = pos - w0;
  let A, B, g;
  if (w0 === last) { A = mRanks(last, ms.prevOv); B = mRanks(last, ms.overrides); g = ms.wiF; }
  else { A = mRanks(w0, null); B = mRanks(w1, w1 === last ? ms.overrides : null); g = f; }
  const ids = new Set([...A.rows.slice(0, TOPN + 6), ...B.rows.slice(0, TOPN + 6)].map(r => r.c.id));
  const wt = weight(), wShow = Math.round(pos);
  const prevR = wShow > 0 ? mRanks(wShow - 1, null) : null;
  const items = [];
  ids.forEach(id => {
    const a = A.byId.get(id), b = B.byId.get(id);
    const base = a || b;
    const pulse = lerp(a ? a.pulse : b.pulse, b ? b.pulse : a.pulse, g);
    const fit = lerp(a ? a.fit : b.fit, b ? b.fit : a.fit, g);
    const score = lerp(a ? a.score : -10, b ? b.score : -10, g);   // 후보에서 빠지면 아래로 가라앉음
    const up = (b?.rank ?? 1e9) < (a?.rank ?? 1e9);
    const c = base.c;
    const evs = c.events.filter(e => e[0] === wShow && EVK[e[1]]);
    const isOv = ms.overrides[id] && wShow === last;
    const chips = (isOv ? `<span class="evchip warn">가상 ${esc(D.meta.whatif[ms.overrides[id]].replace(/ \(.*\)/, ""))}</span>` : "") +
      evs.map(e => `<span class="evchip ${EVK[e[1]][1]}">${EVK[e[1]][0]}${e[2] ? " " + SECTOR_KO[e[2]] : ""}</span>`).join("");
    items.push({ id, c, name: c.mask, sub: `${c.bins[0]}, ${c.bins[2]}`, score, pulse, fit, sp: wt * pulse, sf: (1 - wt) * fit,
      chips, chipsKey: wShow + "|" + (isOv ? ms.overrides[id] : ""), up });
  });
  items.sort((x, y) => y.score - x.score);
  if (prevR) items.forEach((it, i) => {
    const pr = prevR.byId.get(it.id)?.rank;
    it.mv = pr == null || pr > TOPN ? { cls: "new", t: "새로" } : pr > i + 1 ? { cls: "up", t: `▲${pr - i - 1}` } : pr < i + 1 ? { cls: "down", t: `▼${i + 1 - pr}` } : null;
  });
  return items;
}
function mRender(instant) {
  const s = mySeller();
  $("#match-title").textContent = `${sellerLabel(s)}에 맞는 고객`;
  const w = Math.round(ms.pos), k = profileIdx(w);
  mBoard.sel = ms.sel;
  mBoard.update(mItems(ms.pos), instant);
  $("#m-week-label").textContent = weekLabel(w);
  if (w !== ms.lastW || instant) {
    ms.lastW = w;
    const cur = mRanks(w, w === NW - 1 ? ms.overrides : null);
    $("#match-sub").textContent = k < 0 ? "1월은 판매 결과가 쌓이기 전이라 적합도 없이 Pulse로만 정렬합니다."
      : `적합도는 나와 비슷한 판매자 ${neighbors(s).length}명과 내 판매 결과(${D.meta.profile_cuts[k]} 이전 확정분)로 계산합니다. 후보 ${cur.rows.length.toLocaleString()}명.`;
    renderChanges(w, cur);
    renderDetail(cur);
  }
}
function renderChanges(w, cur) {
  const ch = $("#m-changes");
  if (w === 0) { ch.innerHTML = `<li class="hint">첫 주라 비교할 이전 주가 없습니다.</li>`; return; }
  const prev = mRanks(w - 1, null), s = mySeller();
  const top = cur.rows.slice(0, TOPN), keep = new Set(top.map(r => r.c.id));
  const items = [];
  top.forEach(r => { const p = prev.byId.get(r.c.id)?.rank; if (p == null || p > TOPN) items.push(`<li><span class="tag up">진입</span><span><b>${esc(r.c.mask)}</b> ${r.rank}위. ${esc(reason(r.c, w, cur))}</span></li>`); });
  prev.rows.slice(0, TOPN).forEach(r => {
    if (keep.has(r.c.id)) return;
    const c = cur.byId.get(r.c.id);
    const why = c ? `${c.rank}위로 내려감. ${reason(r.c, w, cur)}` : `후보에서 빠짐 (${eligible(r.c, s, w) || "?"})`;
    items.push(`<li><span class="tag down">이탈</span><span><b>${esc(r.c.mask)}</b> ${esc(why)}</span></li>`);
  });
  ch.innerHTML = items.join("") || `<li class="hint">상위 ${TOPN}명 구성이 지난주와 같습니다.</li>`;
}
function reason(c, w, cur) {
  const a = c.pulse_w[w - 1], b = cur.byId.get(c.id)?.pulse ?? c.pulse_w[w];
  const evs = c.events.filter(e => e[0] === w && EVK[e[1]]).map(e => EVK[e[1]][0]);
  const d = a == null ? "이번 주 신규 후보" : `Pulse ${fx(a, 0)}에서 ${fx(b, 0)}`;
  return d + (evs.length ? ` (${evs.join(", ")})` : ms.overrides[c.id] && w === NW - 1 ? " (가상 사건)" : "");
}
function renderDetail(cur) {
  const box = $("#m-detail");
  const r = cur.byId.get(ms.sel);
  if (!r) { box.innerHTML = `<h3>고객 상세</h3><p class="hint">순위표에서 고객을 고르면 Pulse 추이, 내 상품과 맞는 이유, 가상 사건 버튼이 나옵니다.</p>`; return; }
  const c = r.c, bought = !!ms.bought[c.id];
  const W = 300, H = 64, x = i => 4 + i / (NW - 1) * (W - 8), y = v => 4 + (1 - v / 100) * (H - 8);
  const path = c.pulse_w.map((v, i) => v == null ? "" : `${c.pulse_w[i - 1] == null ? "M" : "L"}${x(i)},${y(v)}`).join("");
  const parts = [...r.parts].sort((a, b) => b[2] - a[2]);
  const pos = parts.filter(p => p[2] > 0.05).slice(0, 4), neg = parts.filter(p => p[2] < -0.05).slice(-2);
  const P = c.private, w = Math.round(ms.pos), atNow = w === NW - 1;
  box.innerHTML = `<h3>${esc(c.mask)} <small>${esc(c.bins[0])}, ${esc(c.bins[2])}, ${c.bins[1] === "F" ? "여성" : "남성"}</small></h3>
    <dl class="kv"><dt>매칭 점수</dt><dd>${r.score.toFixed(1)} (${r.rank}위)</dd><dt>Pulse</dt><dd>${fx(r.pulse)}</dd><dt>적합도</dt><dd>${fx(r.fit, 0)} / 100</dd></dl>
    <svg class="spark" viewBox="0 0 ${W} ${H}" aria-label="주별 Pulse"><line x1="4" x2="${W - 4}" y1="${y(65)}" y2="${y(65)}" class="grid"/><path d="${path}" class="spark-line"/>
      <line x1="${x(w)}" x2="${x(w)}" y1="0" y2="${H}" class="spark-now"/></svg>
    <p class="hint">주별 Pulse. 세로선은 보고 있는 주, 가로선은 상위 구간(65점)입니다.</p>
    <div class="fit-reasons"><h4>내 상품과 맞는 이유</h4>${pos.map(p => `<div><span>${esc(p[0])} ${esc(p[1])}</span><span class="d up">+${p[2].toFixed(2)}</span></div>`).join("") || "<p class='hint'>아직 판매 결과가 없습니다.</p>"}
      ${neg.map(p => `<div><span>${esc(p[0])} ${esc(p[1])}</span><span class="d down">−${Math.abs(p[2]).toFixed(2)}</span></div>`).join("")}</div>
    <h4>정보 구매 후 공개</h4>
    <dl class="kv ${bought ? "revealed" : "locked"}" ${bought ? "" : 'aria-hidden="true"'}>
      <dt>직업</dt><dd>${esc(P.occupation)}</dd><dt>소득</dt><dd>${esc(P.income)}</dd>
      <dt>가족</dt><dd>${P.married ? "기혼" : "미혼"}, 자녀 ${P.children ?? "?"}명</dd>
      <dt>보험</dt><dd>니즈 ${fx(P.need_ins, 2)}, 월 예산 ${won(P.ins_budget)}</dd>
      <dt>자동차</dt><dd>${P.car_owned ? "보유" : "없음"}, 예산 ${won(P.car_budget)}</dd>
      <dt>MBTI</dt><dd>${esc(P.mbti || "미입력")}</dd><dt>가입</dt><dd>${esc(P.signup)}</dd></dl>
    <button class="buy-btn ${bought ? "" : "primary"}" id="buy-btn" ${bought ? "disabled" : ""}>${bought ? "구매한 고객 (데모)" : "고객 정보 구매 (데모)"}</button>
    <h4>가상 사건 넣어 보기</h4>
    <p class="hint">${atNow ? "사건을 넣으면 이 고객의 Pulse를 다시 계산해 순위가 움직입니다." : "현재 주(7월 5일)로 옮기면 넣을 수 있습니다."}</p>
    <div class="whatif-btns" id="m-whatif">${Object.entries(D.meta.whatif).map(([k, l]) => `<button data-k="${k}" class="${["noshow", "misconduct", "low_review"].includes(k) ? "neg" : "pos"}" aria-pressed="${ms.overrides[c.id] === k}" ${atNow ? "" : "disabled"}>${esc(l.replace(/ \(.*\)/, ""))}</button>`).join("")}</div>`;
  $("#buy-btn").addEventListener("click", () => { ms.bought[c.id] = true; renderDetail(cur); });
  $$("#m-whatif button").forEach(b => b.addEventListener("click", () => {
    ms.prevOv = { ...ms.overrides };
    if (ms.overrides[c.id] === b.dataset.k) delete ms.overrides[c.id]; else ms.overrides[c.id] = b.dataset.k;
    // 가상 사건 전후 점수를 0.7초 동안 보간
    const t0 = performance.now();
    const step = now => {
      ms.wiF = REDUCED ? 1 : easeOut(Math.min(1, (now - t0) / 700));
      mBoard.update(mItems(ms.pos));
      if (ms.wiF < 1) requestAnimationFrame(step); else { ms.prevOv = { ...ms.overrides }; ms.lastW = -1; mRender(); }
    };
    ms.wiF = 0; requestAnimationFrame(step);
  }));
}
$("#m-week").addEventListener("input", e => { mStop(); ms.pos = +e.target.value; mRender(); });
$("#m-week").addEventListener("change", e => glideWeek(Math.round(+e.target.value)));
$("#m-weight").addEventListener("input", e => { $("#m-weight-label").textContent = e.target.value + "%"; ms.lastW = -1; mRender(); });
function glideWeek(t) {
  const from = ms.pos, t0 = performance.now();
  const step = now => { const k = REDUCED ? 1 : easeOut(Math.min(1, (now - t0) / 350)); ms.pos = lerp(from, t, k); $("#m-week").value = ms.pos; mRender(); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
function mStop() { ms.playing = false; cancelAnimationFrame(ms.raf); setPlayBtn($("#m-play"), false, ms.pos >= NW - 1 ? "1월부터 재생" : "이어서 재생"); }
$("#m-play").addEventListener("click", () => {
  if (ms.playing) { mStop(); return; }
  if (ms.pos >= NW - 1) { ms.pos = 0; ms.lastW = -1; mRender(true); }
  ms.playing = true; setPlayBtn($("#m-play"), true, "일시정지");
  let last = performance.now();
  const frame = now => {
    if (!ms.playing) return;
    const dt = Math.min(64, now - last) / 1000; last = now;
    ms.pos = Math.min(NW - 1, ms.pos + dt * 0.75);   // 초당 0.75주
    $("#m-week").value = ms.pos; mRender();
    if (ms.pos >= NW - 1) { mStop(); return; }
    ms.raf = requestAnimationFrame(frame);
  };
  ms.raf = requestAnimationFrame(frame);
});

sellerSel.addEventListener("change", () => {
  state.seller = sellerSel.value; ms.overrides = {}; ms.prevOv = {}; ms.sel = null; ms.lastW = -1;
  mBoard.clear();
  if (cs.tl) { const t = cs.cur; drawPulseChart(); cs.idx = -1; setCursor(t, true); }
  if (!$("#tab-match").hidden) mRender(true);
});

// =============================================================== 3. 신규 판매자 추천
const nsForm = $("#ns-form");
Object.keys(D.mbti_compat).forEach(m => nsForm.mbti.append(new Option(m, m)));
nsForm.mbti.value = "ESFJ";
function syncNsForm() {
  const sec = nsForm.sector.value;
  const lines = [...new Set(sellers.filter(s => s.sector === sec).map(s => s.product_line))];
  nsForm.product_line.innerHTML = ""; lines.forEach(l => nsForm.product_line.append(new Option(l, l)));
  $("#price-label").textContent = sec === "insurance" ? "월 보험료(원)" : sec === "car" ? "차량 가격(원)" : "상품 가격(원)";
  nsForm.price.value = sec === "insurance" ? 80000 : sec === "car" ? 35000000 : 50000;
  nsForm.price.step = sec === "car" ? 1000000 : 1000;
  $$(".ad-only").forEach(e => e.hidden = sec !== "ad"); $$(".cs-only").forEach(e => e.hidden = sec === "ad");
}
nsForm.sector.addEventListener("change", syncNsForm); syncNsForm();
let nsSpec = null;
const nsBoard = new RankBoard($("#ns-list"), 20, null);
const simRows = new Map();
nsForm.addEventListener("submit", e => {
  e.preventDefault();
  const f = new FormData(nsForm);
  const amin = +f.get("age_min"), amax = +f.get("age_max");
  if (!(amin <= amax)) { $("#ns-error").textContent = "최소 연령이 최대 연령보다 큽니다. 두 값을 바꿔 주세요."; return; }
  $("#ns-error").textContent = "";
  nsSpec = { sector: f.get("sector"), product_line: f.get("product_line"), price: +f.get("price"),
    age_min: amin, age_max: amax, gender: f.get("gender") || "ALL",
    mbti: f.get("sector") === "ad" ? null : f.get("mbti"), exp: +f.get("exp") };
  renderNs(true);
});
$("#ns-weight").addEventListener("input", e => { $("#ns-weight-label").textContent = e.target.value + "%"; if (nsSpec) renderNs(false); });
function renderNs(fresh) {
  const nb = neighbors(nsSpec), mx = Math.max(...nb.map(x => x.sim));
  const box = $("#ns-sim");
  if (fresh) { box.innerHTML = ""; simRows.clear(); }
  nb.forEach(x => {
    let row = simRows.get(x.s.id);
    if (!row) {
      row = document.createElement("div"); row.className = "sim-row";
      row.innerHTML = `<span>${esc(sellerLabel(x.s))}<small>완료 ${x.s.stats.n_comp}건, 구매 ${x.s.stats.n_buy}건</small></span><span class="sim-track"><span class="sim-fill"></span></span><span class="num"></span>`;
      box.append(row); simRows.set(x.s.id, row);
    }
    row.querySelector(".num").textContent = x.sim.toFixed(2);
    requestAnimationFrame(() => requestAnimationFrame(() => { row.querySelector(".sim-fill").style.transform = `scaleX(${x.sim / mx})`; }));
  });
  const w = NW - 1, wt = +$("#ns-weight").value / 100, { rows, prof } = rankAt(nsSpec, w, wt);
  const tr = [];
  for (const f of [...FEATS, "tags"]) for (const b in prof.freq[f] || {}) {
    if (f === "age" && (parseInt(b) + 9 < nsSpec.age_min || parseInt(b) > nsSpec.age_max)) continue;
    const p = (POP.bins[f]?.[b] || 0) / POP.W; const q = prof.freq[f][b];
    if (p > 0.03 && q > 0.08) tr.push([f, b, q / p]);
  }
  tr.sort((a, b) => b[2] - a[2]);
  $("#ns-traits").innerHTML = tr.slice(0, 8).map(t => `<span class="trait">${esc(FKO[t[0]])} ${esc(t[1])} <b>${t[2].toFixed(1)}배</b></span>`).join("");
  if (fresh) nsBoard.clear();
  nsBoard.update(rows.slice(0, 22).map(r => {
    const parts = [...r.parts].sort((a, b) => b[2] - a[2]).slice(0, 2);
    return { id: r.c.id, name: r.c.mask, sub: `${r.c.bins[0]}, ${r.c.bins[2]}`, score: r.score, pulse: r.pulse, fit: r.fit,
      sp: wt * r.pulse, sf: (1 - wt) * r.fit, chipsKey: parts.map(p => p[1]).join(),
      chips: parts.map(p => `<span class="evchip">${esc(p[0])} ${esc(p[1])}</span>`).join("") };
  }), false);
  $("#ns-empty").hidden = rows.length > 0;
}

// 시작
renderCustList();
selectCustomer(D.timelines[0]);
$$(".cust-item")[0]?.setAttribute("aria-current", "true");
nsForm.requestSubmit ? nsForm.requestSubmit() : nsForm.dispatchEvent(new Event("submit"));
})();
