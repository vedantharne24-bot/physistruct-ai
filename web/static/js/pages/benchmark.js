// Benchmark: interactive charts over the real result files + a before/after comparison slider.
import { getJSON, b64ToU8, METHOD } from "../api.js";
import { lineChart, hBars, groupedBars, hideTip } from "../charts.js";
import { drawMu } from "../img2d.js";

const ORDER = ["fbp", "sart", "sart_tv", "plain_inr", "unet16", "unet_mixed", "physistruct", "hybrid"];
const DOSES = [["1e3", "10³ (high noise)"], ["1e4", "10⁴"], ["1e5", "10⁵"], ["inf", "∞ (ideal)"]];
const METRICS = [["dice_tol", "Dice (1px tol.)", 0, 1], ["dice", "Dice (strict)", 0, 1], ["psnr", "PSNR (dB)", 10, 36], ["ssim", "SSIM", 0, 1]];
const SETS = { networks: "Crack networks", material: "Different material", square: "Square specimen" };
const ABL = [["physistruct", "Full PhysiStruct"], ["abl_no_sup", "− support prior"], ["abl_no_tv", "− TV prior"],
  ["abl_no_mat", "− material prior"], ["abl_poisson_only", "Poisson data term only"], ["abl_mse", "MSE instead of Poisson"],
  ["plain_inr", "No physics (plain INR)"]];

export async function mount(root) {
  root.innerHTML = `
  <div class="section-head" style="margin-top:0"><div><div class="kicker">Evidence · held-out test specimens</div><h2>Benchmark</h2></div>
    <p>Every hyperparameter and crack threshold tuned on separate validation specimens. Paired Wilcoxon tests in the report.</p></div>
  <div class="bench">
    <div class="panel hud"><div class="panel-title"><span class="idx">A</span> Where learning wins</div><p class="muted" id="learnTxt" style="margin:0">…</p></div>
    <div class="panel hud"><div class="panel-title"><span class="idx">B</span> Where physics wins</div><p class="muted" id="physTxt" style="margin:0">…</p></div>

    <div class="panel hud wide">
      <div class="panel-title"><span class="idx">01</span> Accuracy vs number of X-ray views <span class="tag" id="n2d"></span></div>
      <div class="row" style="margin-bottom:10px"><div class="seg" id="metSeg">${METRICS.map(([k, l], i) => `<button data-v="${k}" class="${i ? "" : "on"}">${l}</button>`).join("")}</div></div>
      <div id="cViews"></div>
    </div>
    <div class="panel hud"><div class="panel-title"><span class="idx">02</span> Robustness to photon noise <span class="tag">16 views</span></div><div id="cNoise"></div></div>
    <div class="panel hud"><div class="panel-title"><span class="idx">03</span> Distribution shift <span class="tag">unseen specimen types</span></div>
      <div class="row" style="margin-bottom:10px"><div class="seg" id="oodSeg"><button data-v="16" class="on">16 views</button><button data-v="8">8 views</button></div></div>
      <div id="cOod"><div class="dim mono">Running on the GPU. Results appear here when the experiment finishes.</div></div></div>
    <div class="panel hud"><div class="panel-title"><span class="idx">04</span> 3D reconstruction <span class="tag" id="n3d"></span></div><div id="c3d"></div></div>
    <div class="panel hud"><div class="panel-title"><span class="idx">05</span> Ablation: what each part contributes <span class="tag">16 views</span></div><div id="cAbl"></div></div>
    <div class="panel hud wide"><div class="panel-title"><span class="idx">06</span> Physics check: does the image explain the scan? <span class="tag">χ², log scale · 16 views</span></div>
      <p class="muted" style="margin:0 0 10px">Each reconstruction is re-projected and compared with the X-rays that were actually measured. χ² ≈ 10⁰ = 1 means it explains them to the noise level; ≫ 1 means it contradicts them. No ground truth is needed, so this check also works on real scans.</p>
      <div id="cCons"><div class="dim mono">Run scripts/consistency.py to compute it.</div></div></div>

    <div class="panel hud wide">
      <div class="panel-title"><span class="idx">07</span> Specimen explorer <span class="tag">drag the divider</span></div>
      <div class="row" style="margin-bottom:12px;gap:14px">
        <label class="field">Specimen<select id="exSeed"></select></label>
        <label class="field">Views<select id="exViews"><option>8</option><option selected>16</option><option>32</option><option>64</option></select></label>
        <label class="field">Left<select id="exL"></select></label>
        <label class="field">Right<select id="exR"></select></label>
      </div>
      <div style="display:grid;grid-template-columns:minmax(0,560px) 1fr;gap:20px;align-items:start">
        <div class="compare" id="cmp"><canvas id="cmpL"></canvas><canvas id="cmpR"></canvas><div class="handle" id="cmpH"></div>
          <div class="side-label" id="lblL" style="left:10px"></div><div class="side-label" id="lblR" style="right:10px"></div></div>
        <div>
          <table class="data" id="exTable"></table>
          <p class="dim" style="font-size:13px;margin-top:14px">Detected cracks are drawn in orange. Each method's crack threshold was tuned on the validation specimens for this number of views.</p>
        </div>
      </div>
    </div>
    <div class="panel hud"><div class="panel-title"><span class="idx">08</span> Upgrade: texture-aware crack detection <span class="tag">E9 · 16 views</span></div>
      <p class="muted" style="margin:0 0 10px">A crack is a pixel much darker than its <b>own neighbourhood</b>, not than one global value, so the texture of a material is not mistaken for cracks. Thresholds tuned on validation only; same reconstructions. <b>A mode for textured materials:</b> it helps a lot there, while on homogeneous materials PhysiStruct does slightly better with the global threshold.</p>
      <div id="cTex"><div class="dim mono">Run scripts/texture_detector.py to compute it.</div></div></div>
    <div class="panel hud"><div class="panel-title"><span class="idx">09</span> Upgrade: automatic crack report <span class="tag">E10 · 16 views</span></div>
      <p class="muted" style="margin:0 0 10px">Every detected crack is measured: length, width, angle, position. Share of test specimens where the report counts <b>exactly</b> the right number of cracks:</p>
      <div id="cRep"><div class="dim mono">Run scripts/crack_report_eval.py to compute it.</div></div></div>
  </div>`;
  const $ = (s) => root.querySelector(s);
  const S = await getJSON("/api/summary", { cached: false });
  const col = (m) => METHOD[m]?.color ?? "#888";
  const lab = (m) => METHOD[m]?.label ?? m;
  $("#n2d").textContent = `${S.n2d} specimens · mean ± s.e.m.`;
  $("#n3d").textContent = `${S.n3d} specimens`;

  // ---- A/B narrative from the numbers
  const v = S.views?.dice_tol ?? {};
  const at = (m, V) => v[m]?.[String(V)]?.[0];
  const nz = S.noise?.dice_tol ?? {};
  const f = (x) => (x == null ? "—" : x.toFixed(3));
  $("#learnTxt").innerHTML = `A U-Net trained on <b>2,000 labelled specimens</b> of the same kind is the most accurate when test data looks like its training data:
    Dice ${f(at("unet16", 16))} at 16 views vs ${f(at("physistruct", 16))} for PhysiStruct.`;
  $("#physTxt").innerHTML = `PhysiStruct needs <b>no labelled data</b> and stays consistent with the measurements. Under noise the 16-view U-Net never saw,
    it collapses to ${f(nz.unet16?.["1e3"]?.[0])} while PhysiStruct keeps ${f(nz.physistruct?.["1e3"]?.[0])}.
    ${at("hybrid", 16) != null ? `The hybrid (U-Net prior + physics) reaches ${f(at("hybrid", 16))} at 16 views.` : ""}
    ${S.ood?.material?.["16"]?.unet_mixed && S.consistency?.material?.unet_mixed
      ? `On an unfamiliar material the U-Net collapses (Dice ${f(S.ood.material["16"].unet_mixed[0])}) and its image contradicts the scan
         (χ² ${Math.round(S.consistency.material.unet_mixed)} vs ${S.consistency.material.physistruct?.toFixed(2)} for PhysiStruct): the physics check flags it without ground truth.` : ""}`;

  // ---- 01 views
  const views = [8, 16, 32, 64];
  const drawViews = (key) => {
    const [, label, lo, hi] = METRICS.find((m) => m[0] === key);
    const data = S.views[key] ?? {};
    lineChart($("#cViews"), {
      xs: views.map(String), xLabel: "X-ray views", yMin: lo, yMax: hi, fmt: key === "psnr" ? (x) => x.toFixed(1) : (x) => x.toFixed(3),
      highlight: ["physistruct", "hybrid"],
      series: ORDER.filter((m) => data[m]).map((m) => ({ key: m, label: lab(m), color: col(m),
        points: views.map((V, i) => [i, data[m][String(V)]?.[0] ?? null, data[m][String(V)]?.[1] ?? 0]) })),
    });
  };
  $("#metSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("#metSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    drawViews(b.dataset.v);
  });
  drawViews("dice_tol");

  // ---- 02 noise
  lineChart($("#cNoise"), {
    xs: DOSES.map((d) => d[1]), xLabel: "photons per detector bin", highlight: ["physistruct", "hybrid"],
    series: ORDER.filter((m) => nz[m]).map((m) => ({ key: m, label: lab(m), color: col(m),
      points: DOSES.map(([k], i) => [i, nz[m][k]?.[0] ?? null, nz[m][k]?.[1] ?? 0]) })),
  });

  // ---- 03 distribution shift
  const drawOod = (V) => {
    if (!S.ood) return;
    const keys = [...ORDER, "physistruct_blind"].filter((m) => Object.values(S.ood).some((s) => s[V]?.[m]))
      .map((m) => ({ key: m, label: m === "physistruct_blind" ? "PhysiStruct (material unknown)" : lab(m), color: m === "physistruct_blind" ? "#7fe8f2" : col(m) }));
    groupedBars($("#cOod"), {
      keys, groups: Object.keys(SETS).filter((s) => S.ood[s]).map((s) => ({
        label: SETS[s], values: keys.map((k) => ({ key: k.key, value: S.ood[s][V]?.[k.key]?.[0] })) })),
    });
  };
  $("#oodSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("#oodSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    drawOod(b.dataset.v);
  });
  drawOod("16");

  // ---- 06 physics check: chi2 of each image against its own scan (log scale, bar = log10(chi2) + 2)
  if (S.consistency) {
    const C = S.consistency, groups = [["test", "Familiar specimens"], ...Object.entries(SETS)].filter(([g]) => C[g]);
    const sup = (n) => `10${String(n).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d])}`;
    const keys = ORDER.filter((m) => groups.some(([g]) => C[g][m] != null)).map((m) => ({ key: m, label: lab(m), color: col(m) }));
    groupedBars($("#cCons"), {
      keys, yMax: 5,
      fmt: (v) => {
        if (Math.abs(v - Math.round(v)) < 1e-9) return sup(Math.round(v) - 2);    // axis ticks
        const c = 10 ** (v - 2);
        return `χ² ${c < 10 ? c.toFixed(2) : c.toFixed(0)}`;
      },
      groups: groups.map(([g, label]) => ({ label, values: keys.map((k) => ({
        key: k.key, value: C[g][k.key] != null ? Math.max(0, Math.log10(C[g][k.key]) + 2) : null })) })),
    });
  }

  // ---- 04 3D
  const v3 = S.views3d?.dice_tol ?? {};
  const k3 = ["fbp", "sart", "sart_tv", "plain_inr", "physistruct"].filter((m) => v3[m]).map((m) => ({ key: m, label: lab(m), color: col(m) }));
  groupedBars($("#c3d"), { keys: k3, groups: ["8", "16"].map((V) => ({ label: `${V} views`, values: k3.map((k) => ({ key: k.key, value: v3[k.key]?.[V]?.[0] })) })) });

  // ---- 05 ablation
  const ab = S.ablation ?? {};
  hBars($("#cAbl"), {
    xLabel: "Crack Dice (1px tolerance)",
    bars: ABL.filter(([m]) => ab[m]).map(([m, l]) => ({ label: l, value: ab[m][0], color: m === "physistruct" ? "#2ef2ff" : m === "plain_inr" ? "#eb6834" : "rgba(46,242,255,0.45)", strong: m === "physistruct" })),
  });

  // ---- 08 texture-aware detection (E9): global vs texture-aware, per specimen set
  if (S.texture) {
    const sets = [["test", "Standard"], ["networks", "Crack networks"], ["material", "Textured material"], ["square", "Square"]]
      .filter(([s]) => S.texture[s]?.["16"]);
    const pairs = [["sart_tv", 0, "SART+TV · global", "rgba(27,175,122,0.45)"], ["sart_tv", 1, "SART+TV · texture-aware", "#1baf7a"],
      ["physistruct", 0, "PhysiStruct · global", "rgba(46,242,255,0.4)"], ["physistruct", 1, "PhysiStruct · texture-aware", "#2ef2ff"]];
    groupedBars($("#cTex"), {
      keys: pairs.map(([m, k, l, c]) => ({ key: `${m}${k}`, label: l, color: c })),
      groups: sets.map(([s, label]) => ({ label, values: pairs.map(([m, k]) => ({ key: `${m}${k}`, value: S.texture[s]["16"][m]?.[k] })) })),
    });
  }
  // ---- 09 crack report accuracy (E10)
  if (S.crack_report?.["16"]) {
    const R = S.crack_report["16"];
    hBars($("#cRep"), {
      xMax: 1, fmt: (v) => `${Math.round(v * 100)}%`, xLabel: "specimens with the right crack count",
      bars: ["fbp", "sart_tv", "unet_mixed", "physistruct", "hybrid"].filter((m) => R[m]).map((m) => ({
        label: `${lab(m)} · length error ${Math.round(R[m].len_err * 100)}%`, value: R[m].count_ok, color: col(m), strong: m === "physistruct" || m === "hybrid" })),
    });
  }

  // ---- 06 explorer
  const specs = await getJSON("/api/specimens2d");
  $("#exSeed").innerHTML = specs.map((s) => `<option value="${s.seed}">#${s.seed} · cracks ${s.cracks.join("/")} px</option>`).join("");
  $("#exSeed").value = "2001";
  const opts = ["gt", ...ORDER].map((m) => `<option value="${m}">${m === "gt" ? "Ground truth" : lab(m)}</option>`).join("");
  $("#exL").innerHTML = opts; $("#exR").innerHTML = opts;
  $("#exL").value = "sart_tv"; $("#exR").value = "physistruct";
  const cache = {};
  const get = async (seed, m, V) => {
    const k = `${seed}|${m}|${V}`;
    if (!cache[k]) cache[k] = getJSON(`/api/recon2d?seed=${seed}&method=${m}&views=${V}`).catch(() => null);
    return cache[k];
  };
  async function drawExplorer() {
    const seed = $("#exSeed").value, V = $("#exViews").value, L = $("#exL").value, R = $("#exR").value;
    const [a, b] = await Promise.all([get(seed, L, V), get(seed, R, V)]);
    for (const [c, d] of [[$("#cmpL"), a], [$("#cmpR"), b]]) {
      if (d) drawMu(c, b64ToU8(d.mu), d.size, b64ToU8(d.crack), { scale: 2 });
      else c.getContext("2d").clearRect(0, 0, c.width, c.height);
    }
    $("#lblL").textContent = L === "gt" ? "GROUND TRUTH" : lab(L).toUpperCase();
    $("#lblR").textContent = R === "gt" ? "GROUND TRUTH" : lab(R).toUpperCase();
    const rows = await Promise.all(ORDER.map(async (m) => [m, await get(seed, m, V)]));
    $("#exTable").innerHTML = `<tr><th>Method</th><th>Dice tol.</th><th>Dice</th><th>PSNR</th></tr>` + rows.filter(([, d]) => d)
      .map(([m, d]) => `<tr class="${m === "physistruct" || m === "hybrid" ? "ours" : ""}"><td>${lab(m)}</td><td>${d.metrics.dice_tol?.toFixed(3) ?? "—"}</td><td>${d.metrics.dice?.toFixed(3) ?? "—"}</td><td>${d.metrics.psnr?.toFixed(1) ?? "—"}</td></tr>`).join("");
  }
  for (const id of ["#exSeed", "#exViews", "#exL", "#exR"]) $(id).addEventListener("change", drawExplorer);
  const cmp = $("#cmp"), handle = $("#cmpH"), right = $("#cmpR");
  const setSplit = (x) => { const p = Math.max(0, Math.min(100, x)); handle.style.left = `${p}%`; right.style.clipPath = `inset(0 0 0 ${p}%)`; };
  let drag = false;
  cmp.addEventListener("pointerdown", (e) => { drag = true; cmp.setPointerCapture(e.pointerId); move(e); });
  const move = (e) => { if (!drag) return; const r = cmp.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width * 100); };
  cmp.addEventListener("pointermove", move);
  cmp.addEventListener("pointerup", () => { drag = false; });
  setSplit(50);
  await drawExplorer();
}

export function unmount() { hideTip(); }
