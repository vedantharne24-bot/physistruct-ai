// Lightweight SVG charts: line (with crosshair tooltip) and horizontal / grouped bars.
const NS = "http://www.w3.org/2000/svg";
let tipEl = null;

function tip() {
  if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "tooltip"; document.body.appendChild(tipEl); }
  return tipEl;
}
export function hideTip() { tipEl?.classList.remove("show"); }

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent?.appendChild(e);
  return e;
}

/**
 * series: [{ key, label, color, points: [[xIndex, y, err]] }]
 * xs: labels for x positions (evenly spaced), yMin/yMax, fmt(y)
 */
export function lineChart(host, { series, xs, xLabel = "", yMin = 0, yMax = 1, fmt = (v) => v.toFixed(3), highlight = [] }) {
  host.innerHTML = "";
  const W = Math.max(420, Math.round(host.clientWidth || 660)), H = 330, m = { l: 48, r: 18, t: 14, b: 44 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" }, host);
  const X = (i) => m.l + (xs.length === 1 ? 0.5 : i / (xs.length - 1)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - yMin) / (yMax - yMin)) * (H - m.t - m.b);
  for (let k = 0; k <= 5; k++) {
    const v = yMin + (k / 5) * (yMax - yMin);
    el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid-line" }, svg);
    el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = fmt(v).replace(/0+$/, "").replace(/\.$/, "");
  }
  xs.forEach((x, i) => { el("text", { x: X(i), y: H - m.b + 20, "text-anchor": "middle" }, svg).textContent = x; });
  el("text", { x: (W + m.l) / 2, y: H - 6, "text-anchor": "middle", style: "fill:var(--text-2)" }, svg).textContent = xLabel;
  el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, svg);

  const groups = {};
  for (const s of series) {
    const g = el("g", { "data-key": s.key }, svg);
    groups[s.key] = g;
    const pts = s.points.filter((p) => p[1] != null);
    // error band
    if (pts.some((p) => p[2])) {
      const up = pts.map((p) => `${X(p[0])},${Y(Math.min(yMax, p[1] + (p[2] || 0)))}`);
      const dn = pts.slice().reverse().map((p) => `${X(p[0])},${Y(Math.max(yMin, p[1] - (p[2] || 0)))}`);
      el("polygon", { points: [...up, ...dn].join(" "), fill: s.color, opacity: 0.1 }, g);
    }
    const wide = highlight.includes(s.key);
    el("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${X(p[0])},${Y(p[1])}`).join(""), class: "series", stroke: s.color,
      "stroke-width": wide ? 3.2 : 2.2, style: wide ? `filter:drop-shadow(0 0 6px ${s.color})` : "" }, g);
    for (const p of pts) el("circle", { cx: X(p[0]), cy: Y(p[1]), r: wide ? 5 : 4, fill: s.color, stroke: "#050912", "stroke-width": 2 }, g);
  }
  // crosshair + tooltip
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "rgba(46,242,255,.35)", "stroke-dasharray": "3 3", opacity: 0 }, svg);
  const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
  hit.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * W;
    let i = Math.round(((px - m.l) / (W - m.l - m.r)) * (xs.length - 1));
    i = Math.max(0, Math.min(xs.length - 1, i));
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("opacity", 1);
    const rows = series.filter((s) => !groups[s.key].classList.contains("dimmed"))
      .map((s) => [s, s.points.find((p) => p[0] === i)]).filter(([, p]) => p && p[1] != null)
      .sort((a, b) => b[1][1] - a[1][1]);
    const t = tip();
    t.innerHTML = `<div class="t-head">${xLabel.toUpperCase()}: ${xs[i]}</div>` + rows.map(([s, p]) =>
      `<div class="t-row"><span><i style="background:${s.color}"></i>${s.label}</span><b>${fmt(p[1])}</b></div>`).join("");
    t.style.left = `${Math.min(window.innerWidth - 240, e.clientX + 16)}px`;
    t.style.top = `${e.clientY + 12}px`;
    t.classList.add("show");
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("opacity", 0); hideTip(); });

  const legend = document.createElement("div");
  legend.className = "legend";
  legend.innerHTML = series.map((s) => `<span class="item" data-key="${s.key}"><span class="sw" style="background:${s.color}"></span>${s.label}</span>`).join("");
  legend.addEventListener("click", (e) => {
    const it = e.target.closest(".item"); if (!it) return;
    it.classList.toggle("off");
    groups[it.dataset.key].classList.toggle("dimmed");
  });
  host.appendChild(legend);
}

/** Horizontal bars. bars: [{ label, value, err, color, note }] */
export function hBars(host, { bars, xMax = 1, fmt = (v) => v.toFixed(3), xLabel = "" }) {
  host.innerHTML = "";
  const rowH = 34, W = Math.max(420, Math.round(host.clientWidth || 660)), m = { l: 230, r: 60, t: 6, b: 34 };
  const H = m.t + m.b + bars.length * rowH;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" }, host);
  const X = (v) => m.l + (v / xMax) * (W - m.l - m.r);
  for (let k = 0; k <= 4; k++) {
    const v = (k / 4) * xMax;
    el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: "grid-line" }, svg);
    el("text", { x: X(v), y: H - m.b + 18, "text-anchor": "middle" }, svg).textContent = fmt(v).replace(/0+$/, "").replace(/\.$/, "");
  }
  el("text", { x: (W + m.l) / 2, y: H - 4, "text-anchor": "middle", style: "fill:var(--text-2)" }, svg).textContent = xLabel;
  bars.forEach((b, i) => {
    const y = m.t + i * rowH + 7, h = 20;
    el("text", { x: m.l - 12, y: y + 14, "text-anchor": "end", style: `fill:${b.strong ? "var(--text)" : "var(--text-2)"};font-family:var(--sans);font-size:12.5px` }, svg).textContent = b.label;
    el("rect", { x: m.l, y, width: X(xMax) - m.l, height: h, rx: 4, fill: "rgba(120,200,255,0.05)" }, svg);
    const bar = el("rect", { x: m.l, y, width: 0, height: h, rx: 4, fill: b.color, style: b.strong ? `filter:drop-shadow(0 0 8px ${b.color})` : "" }, svg);
    requestAnimationFrame(() => { bar.style.transition = "width .9s cubic-bezier(.2,.7,.2,1)"; bar.setAttribute("width", Math.max(0, X(b.value) - m.l)); });
    if (b.err) el("line", { x1: X(Math.max(0, b.value - b.err)), x2: X(Math.min(xMax, b.value + b.err)), y1: y + h / 2, y2: y + h / 2, stroke: "rgba(232,243,255,.55)", "stroke-width": 1.5 }, svg);
    el("text", { x: X(b.value) + 8 + (b.err ? (X(b.err) - m.l) : 0), y: y + 14, style: "fill:var(--text);font-size:12px" }, svg).textContent = fmt(b.value);
  });
}

/** Grouped vertical bars. groups: [{ label, values: [{key, value, err}] }], keys: [{key,label,color}] */
export function groupedBars(host, { groups, keys, yMax = 1, fmt = (v) => v.toFixed(3), yLabel = "" }) {
  host.innerHTML = "";
  const W = Math.max(420, Math.round(host.clientWidth || 660)), H = 300, m = { l: 44, r: 12, t: 14, b: 40 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" }, host);
  const Y = (v) => H - m.b - (v / yMax) * (H - m.t - m.b);
  for (let k = 0; k <= 5; k++) {
    const v = (k / 5) * yMax;
    el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid-line" }, svg);
    el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = fmt(v).replace(/0+$/, "").replace(/\.$/, "");
  }
  const gw = (W - m.l - m.r) / groups.length, bw = Math.min(22, (gw - 18) / keys.length);
  groups.forEach((g, gi) => {
    const x0 = m.l + gi * gw + (gw - bw * keys.length) / 2;
    el("text", { x: m.l + gi * gw + gw / 2, y: H - m.b + 20, "text-anchor": "middle", style: "fill:var(--text-2);font-family:var(--sans);font-size:12px" }, svg).textContent = g.label;
    keys.forEach((k, ki) => {
      const v = g.values.find((x) => x.key === k.key);
      if (!v || v.value == null) return;
      const x = x0 + ki * bw + 1;
      const r = el("rect", { x, y: Y(0), width: bw - 2, height: 0, rx: 3, fill: k.color }, svg);
      requestAnimationFrame(() => { r.style.transition = "all .9s cubic-bezier(.2,.7,.2,1)"; r.setAttribute("y", Y(v.value)); r.setAttribute("height", Y(0) - Y(v.value)); });
      r.addEventListener("mousemove", (e) => {
        const t = tip();
        t.innerHTML = `<div class="t-head">${g.label}</div><div class="t-row"><span><i style="background:${k.color}"></i>${k.label}</span><b>${fmt(v.value)}</b></div>`;
        t.style.left = `${Math.min(window.innerWidth - 240, e.clientX + 16)}px`; t.style.top = `${e.clientY + 12}px`; t.classList.add("show");
      });
      r.addEventListener("mouseleave", hideTip);
    });
  });
  el("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), class: "axis" }, svg);
  const legend = document.createElement("div");
  legend.className = "legend";
  legend.innerHTML = keys.map((k) => `<span class="item"><span class="sw" style="background:${k.color}"></span>${k.label}</span>`).join("");
  host.appendChild(legend);
}
