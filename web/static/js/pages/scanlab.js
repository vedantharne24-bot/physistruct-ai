// Scan Lab: draw a crack, simulate a sparse X-ray scan, watch the reconstructions live.
import { getJSON, b64ToU8, u8ToB64, scanSocket } from "../api.js";
import { drawMu, drawSinogram, LUT } from "../img2d.js";

const N = 256;
let ws = null, raf = 0, alive = false;
let reports = {}, repMethod = "physistruct";

const st = {
  spec: { kind: "blank", seed: 7, mu: null },
  strokes: new Uint8Array(N * N),
  brush: 2, erase: false, views: 16, dose: "1e4", material: "standard", detector: "global",
  scanning: false, curve: [],
};

export async function mount(root) {
  alive = true;
  Object.assign(st, { brush: 2, erase: false, dose: "1e4", material: "standard", detector: "global", scanning: false, curve: [] });
  reports = {}; repMethod = "physistruct";  // match the fresh UI
  root.innerHTML = `
  <div class="section-head" style="margin-top:0"><div><div class="kicker">Interactive · runs live on the GPU</div><h2>Scan Lab</h2></div>
    <p>Draw a crack into the specimen, choose how many X-rays to take, and watch four reconstructions race, each checked against the measured X-rays.</p></div>
  <div class="lab">
    <div class="grid">
      <div class="panel hud">
        <div class="panel-title"><span class="idx">01</span> Specimen <span class="tag" id="specTag">blank</span></div>
        <div class="draw-wrap" id="drawWrap">
          <canvas id="baseC" width="512" height="512"></canvas>
          <canvas id="strokeC" width="512" height="512"></canvas>
          <div class="draw-hint" id="hint">DRAW A CRACK WITH YOUR MOUSE</div>
        </div>
        <div class="row" style="margin-top:12px">
          <div class="seg" id="brushSeg"><button data-v="1">1 px</button><button data-v="2" class="on">2 px</button><button data-v="3">3 px</button></div>
          <label class="toggle"><input type="checkbox" id="eraser"><span class="sw"></span>Eraser</label>
        </div>
        <div class="row" style="margin-top:10px">
          <span class="dim mono" style="font-size:12px">MATERIAL</span>
          <div class="seg" id="matSeg"><button data-v="standard" class="on">Standard</button><button data-v="unfamiliar" title="Matrix μ 0.6, inclusions 1.0, 8% texture: never seen by the U-Net (E8)">Unfamiliar · textured</button></div>
        </div>
        <div class="row" style="margin-top:10px">
          <button class="btn" id="randBtn">Random specimen</button>
          <button class="btn" id="clearBtn">Clear</button>
        </div>
      </div>
      <div class="panel hud">
        <div class="panel-title"><span class="idx">02</span> Acquisition</div>
        <div class="row"><span class="dim mono" style="font-size:12px">X-RAY VIEWS</span><span class="spacer"></span><b class="mono" id="viewsOut" style="color:var(--cyan)">16</b></div>
        <input type="range" id="views" min="8" max="64" step="4" value="16" aria-label="Number of X-ray views">
        <div class="row" style="margin:8px 0 4px"><span class="dim mono" style="font-size:12px">PHOTON DOSE</span></div>
        <div class="seg" id="doseSeg"><button data-v="1e3">Low 10³</button><button data-v="1e4" class="on">Medium 10⁴</button><button data-v="1e5">High 10⁵</button><button data-v="inf">Ideal</button></div>
        <div class="row" style="margin:10px 0 4px"><span class="dim mono" style="font-size:12px" title="Global: a crack is darker than the matrix value. Texture-aware: darker than its own neighbourhood, so a textured material is not mistaken for cracks.">CRACK DETECTOR</span></div>
        <div class="seg" id="detSeg"><button data-v="global" class="on">Global threshold</button><button data-v="texture">Texture-aware</button></div>
        <button class="btn btn-primary btn-big" id="scanBtn" style="width:100%;margin-top:16px">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3"/></svg>Initiate scan</button>
        <div class="dim mono" style="font-size:11px;margin-top:10px" id="scanNote">A normal CT scan uses ~180 views.</div>
      </div>
    </div>

    <div class="panel hud">
      <div class="panel-title"><span class="idx">03</span> X-ray acquisition <span class="tag" id="acqTag">idle</span></div>
      <div class="acq-stage"><canvas id="acqC" width="720" height="720"></canvas></div>
      <div class="row" style="margin-top:12px"><span class="dim mono" style="font-size:11px">SINOGRAM · ONE ROW PER VIEW</span><span class="spacer"></span><span class="mono dim" style="font-size:11px" id="sinoTag"></span></div>
      <div class="sino-view"><canvas id="sinoC"></canvas></div>
    </div>

    <div class="panel hud">
      <div class="panel-title"><span class="idx">04</span> Reconstruction <span class="tag" id="timeTag"></span></div>
      <div class="recon-grid">
        <div class="imgview" id="v_fbp"><div class="label">FBP · classical</div><canvas></canvas><div class="chi" hidden></div><div class="metric" hidden></div><div class="empty">AWAITING SCAN</div></div>
        <div class="imgview" id="v_sart_tv"><div class="label">SART+TV · iterative</div><canvas></canvas><div class="chi" hidden></div><div class="metric" hidden></div><div class="empty">AWAITING SCAN</div></div>
        <div class="imgview" id="v_unet"><div class="label" style="color:#a99bff">U-Net · trained on 2,000</div><canvas></canvas><div class="chi" hidden></div><div class="metric" hidden></div><div class="empty">AWAITING SCAN</div></div>
        <div class="imgview" id="v_physistruct" style="border-color:var(--line-3)"><div class="label" style="color:var(--cyan)">PhysiStruct · ours</div><canvas></canvas><div class="chi" hidden></div><div class="metric" hidden></div><div class="empty">AWAITING SCAN</div>
          <svg class="ring" id="ring" viewBox="0 0 60 60" style="position:absolute;right:10px;top:10px;z-index:3;display:none"><circle cx="30" cy="30" r="25" fill="rgba(0,0,0,.55)" stroke="rgba(46,242,255,.18)" stroke-width="4"/><circle id="ringArc" cx="30" cy="30" r="25" fill="none" stroke="#2ef2ff" stroke-width="4" stroke-linecap="round" stroke-dasharray="157" stroke-dashoffset="157" transform="rotate(-90 30 30)"/><text id="ringTxt" x="30" y="34" text-anchor="middle" fill="#e8f3ff" font-family="JetBrains Mono" font-size="11">0%</text></svg></div>
        <div class="imgview" id="v_gt"><div class="label" style="color:var(--crack)">Ground truth</div><canvas></canvas><div class="chi" hidden></div><div class="metric" hidden></div><div class="empty">AWAITING SCAN</div></div>
      </div>
      <div style="margin-top:16px" class="grid">
        <div class="row" style="gap:10px"><span class="dim mono" style="font-size:11px">CRACK FOUND (DICE, 1 PX TOLERANCE)</span><span class="spacer"></span>
          <span class="dim mono" style="font-size:11px;width:76px;text-align:right" title="Physics check: the image is re-projected and compared with the measured X-rays. ≈1 = explains the scan to the noise level, ≫1 = contradicts it. Needs no ground truth.">PHYSICS χ²</span></div>
        ${[["fbp", "FBP", "#e87ba4"], ["sart_tv", "SART+TV", "#1baf7a"], ["unet", "U-Net", "#8f7bff"], ["physistruct", "PhysiStruct", "#2ef2ff"]].map(([k, l, c]) => `
          <div class="row" style="gap:10px"><span class="mono" style="width:92px;font-size:12px;color:var(--text-2)">${l}</span>
          <div class="bar" style="flex:1"><i id="bar_${k}" style="background:${c};box-shadow:0 0 10px ${c}"></i></div>
          <span class="mono" id="val_${k}" style="width:44px;text-align:right;font-size:12px">—</span>
          <span class="mono chi-val" id="chi_${k}" style="width:76px;text-align:right;font-size:12px">—</span></div>`).join("")}
        <div class="dim mono" style="font-size:10.5px;line-height:1.5">χ² ≈ 1: the image explains the measured X-rays to the noise level · ≫ 1: it contradicts them. No ground truth needed.</div>
        <svg id="curve" viewBox="0 0 300 70" style="width:100%;height:70px;margin-top:6px"></svg>
      </div>
      <div class="verdict" id="verdict"></div>
    </div>
  </div>
  <div class="lab2">
    <div class="panel hud">
      <div class="panel-title"><span class="idx">05</span> Crack report <span class="tag" id="repTag">after a scan</span></div>
      <div class="seg" id="repSeg" style="margin-bottom:12px"><button data-v="physistruct" class="on">PhysiStruct</button><button data-v="unet">U-Net</button><button data-v="sart_tv">SART+TV</button><button data-v="fbp">FBP</button></div>
      <div id="repBody" class="dim mono" style="font-size:12px">Run a scan: every detected crack is measured (length, width, angle, position) and compared with the truth.</div>
    </div>
    <div class="panel hud">
      <div class="panel-title"><span class="idx">06</span> Scan history <span class="tag" id="histTag">saved automatically</span></div>
      <div id="histBody" class="hist"></div>
    </div>
  </div>`;

  const $ = (s) => root.querySelector(s);
  const baseC = $("#baseC"), strokeC = $("#strokeC");
  const acq = $("#acqC");
  let stageImg = null;

  // ---------------------------------------------------------- specimen & drawing
  async function loadSpecimen(kind, seed, keepStrokes = false) {
    $("#specTag").textContent = "loading…";
    const r = await getJSON(`/api/specimen_image?kind=${kind}&seed=${seed}&material=${st.material}`);
    st.spec = { kind, seed, mu: b64ToU8(r.mu), cracks: r.cracks };
    if (!keepStrokes) st.strokes.fill(0);
    drawMu(baseC, st.spec.mu, N, null, { scale: 2 });
    renderStrokes();
    const mat = st.material === "unfamiliar" ? " · unfamiliar material" : "";
    $("#specTag").textContent = (kind === "blank" ? "blank · draw your crack" : `random #${seed} · ${r.cracks.length} hidden crack${r.cracks.length === 1 ? "" : "s"}`) + mat;
    stageImg = null;
    drawStage(null, 0);
  }

  function renderStrokes() {
    const ctx = strokeC.getContext("2d");
    ctx.clearRect(0, 0, 512, 512);
    const img = ctx.createImageData(N, N);
    for (let i = 0; i < N * N; i++) if (st.strokes[i]) { img.data[i * 4] = 255; img.data[i * 4 + 1] = 122; img.data[i * 4 + 2] = 69; img.data[i * 4 + 3] = 255; }
    const tmp = document.createElement("canvas"); tmp.width = tmp.height = N;
    tmp.getContext("2d").putImageData(img, 0, 0);
    ctx.save();
    ctx.filter = "blur(4px)"; ctx.globalAlpha = 0.9; ctx.drawImage(tmp, 0, 0, 512, 512);
    ctx.filter = "none"; ctx.globalAlpha = 1; ctx.imageSmoothingEnabled = false; ctx.drawImage(tmp, 0, 0, 512, 512);
    ctx.restore();
  }

  function stamp(x, y) {
    const r = st.brush / 2;
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      if (dx * dx + dy * dy > r * r + 0.25) continue;
      const X = Math.round(x + dx), Y = Math.round(y + dy);
      if (X < 0 || Y < 0 || X >= N || Y >= N) continue;
      st.strokes[Y * N + X] = st.erase ? 0 : 1;
    }
  }
  let drawing = false, last = null;
  const toGrid = (e) => { const b = strokeC.getBoundingClientRect(); return [(e.clientX - b.left) / b.width * N, (e.clientY - b.top) / b.height * N]; };
  strokeC.addEventListener("pointerdown", (e) => {
    if (st.scanning) return;
    drawing = true; strokeC.setPointerCapture(e.pointerId); last = toGrid(e); stamp(...last); renderStrokes();
    $("#hint").style.opacity = 0;
  });
  strokeC.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const p = toGrid(e), n = Math.ceil(Math.hypot(p[0] - last[0], p[1] - last[1]) * 2);
    for (let i = 1; i <= n; i++) stamp(last[0] + (p[0] - last[0]) * i / n, last[1] + (p[1] - last[1]) * i / n);
    last = p; renderStrokes();
  });
  const end = () => { drawing = false; };
  strokeC.addEventListener("pointerup", end);
  strokeC.addEventListener("pointercancel", end);

  $("#brushSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("#brushSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    st.brush = +b.dataset.v;
  });
  $("#eraser").addEventListener("change", (e) => { st.erase = e.target.checked; });
  $("#matSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b || st.scanning || b.dataset.v === st.material) return;
    $("#matSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    st.material = b.dataset.v;
    loadSpecimen(st.spec.kind, st.spec.seed, true);           // same specimen and drawn cracks, new material
  });
  $("#clearBtn").addEventListener("click", () => { if (!st.scanning) loadSpecimen("blank", 7); });
  $("#randBtn").addEventListener("click", () => { if (!st.scanning) loadSpecimen("random", 10000 + Math.floor(Math.random() * 89999)); });
  const vIn = $("#views");
  const vFill = () => { vIn.style.setProperty("--fill", `${(vIn.value - 8) / 56 * 100}%`); $("#viewsOut").textContent = vIn.value; st.views = +vIn.value; drawStage(null, 0); };
  vIn.addEventListener("input", vFill); vFill();
  $("#doseSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("#doseSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    st.dose = b.dataset.v;
  });

  // ---------------------------------------------------------- acquisition stage
  function specImg() { const c = document.createElement("canvas"); drawMu(c, st.spec.mu, N, null, { scale: 1, glow: false }); return c; }

  function drawStage(sino, rows, theta = null, profile = null) {
    const ctx = acq.getContext("2d"), W = acq.width, c = W / 2, R = W * 0.3;
    ctx.clearRect(0, 0, W, W);
    // backdrop rings
    ctx.save();
    ctx.strokeStyle = "rgba(46,242,255,0.12)"; ctx.lineWidth = 1;
    for (const r of [R * 1.42, R * 1.58]) { ctx.beginPath(); ctx.arc(c, c, r, 0, Math.PI * 2); ctx.stroke(); }
    for (let i = 0; i < st.views; i++) {                      // planned view angles
      const a = Math.PI * i / st.views;
      for (const s of [1, -1]) {
        ctx.fillStyle = i < rows ? "rgba(46,242,255,0.9)" : "rgba(46,242,255,0.25)";
        ctx.beginPath(); ctx.arc(c - s * Math.cos(a) * R * 1.5, c - s * Math.sin(a) * R * 1.5, 3, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.restore();
    // specimen
    if (st.spec.mu) {
      stageImg = stageImg ?? specImg();
      ctx.save(); ctx.beginPath(); ctx.arc(c, c, R * 1.0, 0, Math.PI * 2); ctx.clip();
      ctx.globalAlpha = 0.85; ctx.drawImage(stageImg, c - R / 0.9, c - R / 0.9, 2 * R / 0.9, 2 * R / 0.9);
      ctx.restore();
    }
    if (theta === null) return;
    const d = [Math.cos(theta), Math.sin(theta)], n = [-Math.sin(theta), Math.cos(theta)];
    const half = R / 0.9, S = half * 1.3;
    // beams
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const nb = 26;
    for (let j = 0; j < nb; j++) {
      const t = -1 + (2 * j + 1) / nb;
      const x0 = c + (t * n[0] - 1.22 * d[0]) * half, y0 = c + (t * n[1] - 1.22 * d[1]) * half;
      const x1 = c + (t * n[0] + 1.22 * d[0]) * half, y1 = c + (t * n[1] + 1.22 * d[1]) * half;
      const g = ctx.createLinearGradient(x0, y0, x1, y1);
      g.addColorStop(0, "rgba(46,242,255,0.55)"); g.addColorStop(1, "rgba(143,123,255,0.15)");
      ctx.strokeStyle = g; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    }
    ctx.restore();
    // source + detector
    const bar = (off, w, color, glow) => {
      ctx.save(); ctx.translate(c + off * d[0] * half, c + off * d[1] * half); ctx.rotate(theta + Math.PI / 2);
      ctx.shadowColor = glow; ctx.shadowBlur = 18; ctx.fillStyle = color; ctx.fillRect(-S * 0.72, -w / 2, S * 1.44, w); ctx.restore();
    };
    bar(-1.3, 10, "#dffcff", "#2ef2ff");
    bar(1.3, 8, "#8f7bff", "#8f7bff");
    // detector profile (this view's row of the sinogram)
    if (profile) {
      ctx.save(); ctx.translate(c + 1.3 * d[0] * half, c + 1.3 * d[1] * half); ctx.rotate(theta + Math.PI / 2);
      ctx.strokeStyle = "#2ef2ff"; ctx.lineWidth = 1.6; ctx.shadowColor = "#2ef2ff"; ctx.shadowBlur = 8; ctx.beginPath();
      for (let k = 0; k < profile.length; k++) {
        const x = -S * 0.72 + (k / (profile.length - 1)) * S * 1.44, y = -8 - profile[k] / 255 * half * 0.35;
        k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke(); ctx.restore();
    }
  }

  function idleSpin() {
    const t0 = performance.now();
    const loop = (t) => {
      if (!alive || !st.scanning || st.acqDone) return;
      drawStage(null, 0, ((t - t0) / 900) % Math.PI);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
  }

  function animateAcquisition(msg) {
    return new Promise((resolve) => {
      const sino = b64ToU8(msg.data), V = msg.views, D = msg.det;
      const per = Math.max(60, Math.min(160, 2400 / V));
      $("#sinoTag").textContent = `${V} views × ${D} detector bins`;
      $("#acqTag").textContent = "acquiring";
      const t0 = performance.now();
      let finished = false;
      const finish = () => {
        if (finished) return;
        finished = true;
        cancelAnimationFrame(raf);
        if (alive) { drawSinogram($("#sinoC"), sino, V, D, V); drawStage(sino, V, null); $("#acqTag").textContent = `${V} views acquired`; }
        resolve();
      };
      const loop = (t) => {
        if (!alive || finished) return finish();
        const f = (t - t0) / per, k = Math.min(V, Math.floor(f));
        const theta = msg.angles[Math.min(V - 1, k)];
        drawSinogram($("#sinoC"), sino, V, D, k + 1);
        drawStage(sino, k + 1, theta, sino.subarray(Math.min(V - 1, k) * D, Math.min(V - 1, k) * D + D));
        if (k < V) raf = requestAnimationFrame(loop);
        else finish();
      };
      st.acqDone = true;
      // the browser pauses animation frames while the window is minimized or hidden (e.g. while
      // presenting slides); a timer makes sure results are never held back behind the animation
      setTimeout(finish, per * V + 400);
      if (document.hidden) finish();
      else raf = requestAnimationFrame(loop);
    });
  }

  // ---------------------------------------------------------- results
  // physics check: chi2 of the image against the measured projections (no ground truth needed)
  const chiFmt = (c) => (c < 10 ? c.toFixed(2) : c < 100 ? c.toFixed(1) : Math.round(c).toString());
  const chiState = (c) => (c <= 2 ? ["good", "✓", "consistent with the scan"]
    : c <= 10 ? ["warn", "~", "partly contradicts the scan"] : ["bad", "✗", "contradicts the scan"]);

  function showChi(id, c) {
    const chip = $(`#v_${id} .chi`), val = $(`#chi_${id}`);
    if (c == null) { chip.hidden = true; val.textContent = st.dose === "inf" ? "n/a" : "—"; val.className = "mono chi-val"; return; }
    const [cls, mark, txt] = chiState(c);
    chip.hidden = false;
    chip.className = `chi ${cls}`;
    chip.textContent = `χ² ${chiFmt(c)} ${mark}`;
    chip.title = `Physics check: χ² = ${chiFmt(c)}, ${txt}`;
    val.textContent = `${chiFmt(c)} ${mark}`;
    val.className = `mono chi-val ${cls}`;
  }

  function show(id, msg, withMetric = true) {
    if (msg.report) reports[id] = msg.report;
    const el = $(`#v_${id}`);
    el.querySelector(".empty").style.display = "none";
    drawMu(el.querySelector("canvas"), b64ToU8(msg.mu), msg.size, b64ToU8(msg.crack), { scale: 2 });
    if (withMetric && msg.dice != null) {
      const m = el.querySelector(".metric");
      m.hidden = false;
      m.innerHTML = `Dice <b>${msg.dice.toFixed(2)}</b> · ${msg.psnr.toFixed(1)} dB`;
      $(`#bar_${id}`).style.width = `${Math.max(0, msg.dice) * 100}%`;
      $(`#val_${id}`).textContent = msg.dice.toFixed(2);
      showChi(id, msg.chi2);
    }
  }

  function drawCurve() {
    const svg = $("#curve"), pts = st.curve;
    if (!pts.length) { svg.innerHTML = ""; return; }
    const x = (i) => 8 + (pts[i].it / pts[pts.length - 1].total) * 284, y = (v) => 62 - v * 54;
    let path = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.d).toFixed(1)}`).join("");
    svg.innerHTML = `<line x1="8" y1="62" x2="292" y2="62" stroke="rgba(120,200,255,.2)"/>
      <text x="8" y="10" fill="#62789a" font-family="JetBrains Mono" font-size="9">PHYSISTRUCT DICE VS ITERATION</text>
      <path d="${path}" fill="none" stroke="#2ef2ff" stroke-width="2" style="filter:drop-shadow(0 0 4px #2ef2ff)"/>
      <circle cx="${x(pts.length - 1)}" cy="${y(pts[pts.length - 1].d)}" r="3.5" fill="#2ef2ff"/>`;
  }

  function reset() {
    for (const id of ["fbp", "sart_tv", "unet", "physistruct", "gt"]) {
      const el = $(`#v_${id}`);
      el.querySelector(".empty").style.display = "grid";
      el.querySelector(".metric").hidden = true;
      el.querySelector(".chi").hidden = true;
      el.querySelector("canvas").getContext("2d").clearRect(0, 0, 9999, 9999);
      el.classList.remove("scanning");
    }
    for (const k of ["fbp", "sart_tv", "unet", "physistruct"]) {
      $(`#bar_${k}`).style.width = "0"; $(`#val_${k}`).textContent = "—";
      $(`#chi_${k}`).textContent = "—"; $(`#chi_${k}`).className = "mono chi-val";
    }
    $("#ring").style.display = "none";
    $("#verdict").classList.remove("show");
    reports = {}; renderReport();
    st.curve = []; drawCurve();
    $("#sinoC").getContext("2d").clearRect(0, 0, 9999, 9999);
  }

  // ---------------------------------------------------------- scan
  $("#scanBtn").addEventListener("click", () => {
    if (st.scanning) return;
    if (st.spec.kind === "blank" && !st.strokes.some((v) => v)) {
      $("#scanNote").innerHTML = `<span style="color:var(--amber)">Draw a crack first, or load a random specimen.</span>`;
      return;
    }
    reset();
    st.scanning = true; st.acqDone = false;
    $("#scanBtn").disabled = true;
    $("#scanBtn").lastChild.textContent = "Scanning…";
    $("#scanNote").textContent = `${st.views} views at dose ${st.dose === "inf" ? "∞" : st.dose} · streaming from GPU`;
    ["fbp", "sart_tv", "unet", "physistruct"].forEach((k) => $(`#v_${k}`).classList.add("scanning"));
    stageImg = null;
    idleSpin();
    const t0 = performance.now();
    const timer = setInterval(() => { $("#timeTag").textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 100);
    let acqPromise = Promise.resolve();
    const results = {};
    const finish = () => {
      st.scanning = false; clearInterval(timer);
      $("#scanBtn").disabled = false; $("#scanBtn").lastChild.textContent = "Initiate scan";
      ["fbp", "sart_tv", "unet", "physistruct"].forEach((k) => $(`#v_${k}`).classList.remove("scanning"));
    };

    ws?.close();
    ws = scanSocket();
    ws.onopen = () => ws.send(JSON.stringify({ kind: st.spec.kind, seed: st.spec.seed, strokes: u8ToB64(st.strokes), views: st.views, I0: st.dose, material: st.material, detector: st.detector }));
    ws.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "busy") { $("#scanNote").textContent = "GPU busy with another scan. Try again in a moment."; finish(); return; }
      if (msg.type === "error") { $("#scanNote").textContent = `Error: ${msg.message}`; finish(); return; }
      if (msg.type === "gt") { await acqPromise; show("gt", msg, false); return; }
      if (msg.type === "sinogram") { cancelAnimationFrame(raf); acqPromise = animateAcquisition(msg); return; }
      if (msg.type === "recon") {
        await acqPromise;
        if (!alive) return;
        results[msg.method] = msg;
        show(msg.method, msg);
        $(`#v_${msg.method}`).classList.remove("scanning");
        if (msg.method === "physistruct") {
          $("#ring").style.display = "block";
          const f = msg.iter / msg.total;
          $("#ringArc").setAttribute("stroke-dashoffset", String(157 * (1 - f)));
          $("#ringTxt").textContent = `${Math.round(f * 100)}%`;
          st.curve.push({ it: msg.iter, total: msg.total, d: msg.dice });
          drawCurve();
          if (msg.iter < msg.total) $("#v_physistruct").classList.add("scanning");
        }
        return;
      }
      if (msg.type === "done") {
        await acqPromise;
        finish();
        const p = results.physistruct?.dice ?? 0, best = Math.max(results.fbp?.dice ?? 0, results.sart_tv?.dice ?? 0);
        const u = results.unet?.dice;
        const novel = st.material === "unfamiliar";
        const pct = (x) => `${(x * 100).toFixed(0)}%`;
        const v = $("#verdict");
        let txt = p >= best
          ? `PhysiStruct recovered <b>${pct(p)}</b> of the crack from ${st.views} X-rays, against <b>${pct(best)}</b> for the best classical method.`
          : novel
            ? (st.detector === "texture"
              ? `On this scan the classical method found more (${pct(best)} vs ${pct(p)}). In a textured material, very thin cracks are hard to tell apart from the texture, even for the texture-aware detector.`
              : `On this scan the classical method found more (${pct(best)} vs ${pct(p)}). On a textured material a single crack threshold confuses texture with thin cracks, a known limitation of our detector.`)
            : `On this scan the classical method found more (${pct(best)} vs ${pct(p)}). Very thin cracks at very few views sit near the information limit of the data.`;
        if (u != null) {
          txt += novel
            ? (u >= 0.5 && u > p ? ` The supervised U-Net found ${pct(u)} even though it never saw this material.`
              : ` The supervised U-Net, which never saw this material, found only ${pct(u)}.`)
            : u > p
              ? ` The supervised U-Net found ${pct(u)}: when a crack resembles its 2,000 training examples, learning wins.`
              : ` The supervised U-Net found only ${pct(u)}: this crack is unlike its training data, while PhysiStruct makes no such assumption.`;
        }
        const cu = results.unet?.chi2, cp = results.physistruct?.chi2;
        if (cu != null && cp != null) {
          txt += cu > 10
            ? ` <b>Physics check:</b> the U-Net's image contradicts the measured X-rays (χ² = ${chiFmt(cu)}), while PhysiStruct's explains them (χ² = ${chiFmt(cp)}). This is visible without any ground truth.`
            : ` <b>Physics check:</b> both learned images agree with the measured X-rays (U-Net χ² = ${chiFmt(cu)}, PhysiStruct χ² = ${chiFmt(cp)}).`;
        }
        if (novel && st.detector === "global")
          txt += " <b>Tip:</b> for a textured material, switch the crack detector to <b>Texture-aware</b>: it compares each pixel with its own neighbourhood.";
        v.innerHTML = `${txt} Total ${msg.time.toFixed(1)} s.` +
          (msg.scan_id ? ` <a class="rep-link" href="/api/scans/${msg.scan_id}/report.png" target="_blank">Open inspection report ↗</a>` : "");
        renderReport();
        loadHistory();
        v.classList.add("show");
      }
    };
    ws.onerror = () => { $("#scanNote").textContent = "Connection to the server failed."; finish(); };
  });

  // ---------------------------------------------------------- crack report + history
  $("#detSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b || st.scanning) return;
    $("#detSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    st.detector = b.dataset.v;
  });
  $("#repSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("#repSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    repMethod = b.dataset.v; renderReport();
  });

  function repCol(title, r, accent) {
    if (!r) return `<div class="rep-col"><div class="rep-h">${title}</div><div class="dim mono" style="font-size:12px">—</div></div>`;
    const rows = r.cracks.slice(0, 6).map((c) => `<tr><td>${c.id}</td><td>${c.length_mm.toFixed(1)} mm</td><td>${c.width_mm.toFixed(2)} mm</td><td>${c.angle_deg.toFixed(0)}°</td><td>(${c.x_mm.toFixed(1)}, ${c.y_mm.toFixed(1)})</td></tr>`).join("");
    return `<div class="rep-col"><div class="rep-h" style="color:${accent}">${title}</div>
      <div class="rep-stats"><div><b>${r.n_cracks}</b><span>${r.n_cracks === 1 ? "crack" : "cracks"}</span></div><div><b>${r.total_length_mm.toFixed(1)}</b><span>mm total</span></div>
      <div><b>${r.longest_mm.toFixed(1)}</b><span>mm longest</span></div><div><b>${r.max_width_mm.toFixed(2)}</b><span>mm widest</span></div></div>
      <table class="rep-table"><tr><th>#</th><th>length</th><th>width</th><th>angle</th><th>position (mm)</th></tr>${rows || '<tr><td colspan="5">no cracks found</td></tr>'}</table></div>`;
  }

  function renderReport() {
    const r = reports[repMethod], g = reports.gt;
    if (!r && !g) {
      $("#repBody").innerHTML = "Run a scan: every detected crack is measured (length, width, angle, position) and compared with the truth.";
      $("#repTag").textContent = "after a scan"; return;
    }
    const name = { physistruct: "PhysiStruct", unet: "U-Net", sart_tv: "SART+TV", fbp: "FBP" }[repMethod];
    $("#repTag").textContent = `field of view 20 mm · ${r && r.mm_per_px ? r.mm_per_px.toFixed(3) : "0.078"} mm/px`;
    $("#repBody").innerHTML = `<div class="rep-grid">${repCol(name + " found", r, "var(--cyan)")}${repCol("Ground truth", g, "var(--crack)")}</div>`;
  }

  async function loadHistory() {
    let list = [];
    try { list = await getJSON("/api/scans", { cached: false }); } catch { list = []; }
    if (!alive) return;
    $("#histTag").textContent = `${list.length} saved`;
    $("#histBody").innerHTML = list.length ? list.map((h) => `
      <div class="hist-row">
        <div class="hist-main"><b>${h.time}</b><span>${h.kind === "blank" ? "drawn crack" : "random #" + h.seed} · ${h.views} views · dose ${h.dose}${h.material === "unfamiliar" ? " · textured" : ""}${h.detector === "texture" ? " · texture-aware" : ""}</span></div>
        <div class="hist-score">PhysiStruct <b>${h.scores?.physistruct != null ? h.scores.physistruct.toFixed(2) : "—"}</b></div>
        <button class="btn btn-small" data-replay="${h.id}">Replay</button>
        <a class="btn btn-small" href="/api/scans/${h.id}/report.png" target="_blank">Report</a>
      </div>`).join("") : `<div class="dim mono" style="font-size:12px">No scans yet. Every finished scan is saved here with its images, scores and an inspection report.</div>`;
  }

  $("#histBody").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-replay]"); if (!b || st.scanning) return;
    const r = await getJSON(`/api/scans/${b.dataset.replay}`, { cached: false });
    reset();
    show("gt", r.gt, false);
    for (const x of r.results) { show(x.method, x); $(`#v_${x.method}`).classList.remove("scanning"); }
    const pr = r.results.find((x) => x.method === "physistruct");
    $("#timeTag").textContent = `replay · ${r.time}`;
    $("#scanNote").textContent = `Replayed from history: ${r.views} views, dose ${r.dose}${r.material === "unfamiliar" ? ", textured material" : ""} (no GPU needed).`;
    const v = $("#verdict");
    v.innerHTML = `Replayed scan from ${r.time}. PhysiStruct found <b>${pr ? (pr.dice * 100).toFixed(0) + "%" : "—"}</b> of the crack. <a class="rep-link" href="/api/scans/${r.id}/report.png" target="_blank">Open inspection report ↗</a>`;
    v.classList.add("show");
    renderReport();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  await loadSpecimen("blank", 7);
  loadHistory();
}

export function unmount() {
  alive = false;
  cancelAnimationFrame(raf);
  ws?.close();
  ws = null;
  st.scanning = false;
}
