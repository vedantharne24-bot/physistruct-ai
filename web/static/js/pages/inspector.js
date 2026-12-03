// 3D Inspector: realistic cut-away / X-ray / volume rendering of reconstructed specimens.
import { getJSON, METHOD } from "../api.js";
import { SpecimenScene } from "../scene3d.js";
import { drawMu } from "../img2d.js";

let scene = null;
let specs = [];
const st = { seed: null, method: "physistruct", views: 8, mode: "cut", axis: "x", pos: 0.0, auto: true };
const METHODS3D = ["gt", "physistruct", "plain_inr", "sart_tv", "sart", "fbp"];

function segHTML(id, items, on) {
  return `<div class="seg" id="${id}">${items.map(([v, l]) => `<button data-v="${v}" class="${String(v) === String(on) ? "on" : ""}">${l}</button>`).join("")}</div>`;
}

export async function mount(root) {
  root.innerHTML = `
  <div class="inspector">
    <div class="viewport" id="vp">
      <div class="loader" id="ld"><div><div class="spinner"></div><div class="msg" id="ldmsg">LOADING VOLUME</div></div></div>
      <div class="hud-overlay">
        <div class="reticle"></div>
        <div class="hud-corner tl">Specimen <b id="hSeed">—</b> · <b id="hViews">8</b> views<br><span id="hMethod">PhysiStruct</span></div>
        <div class="hud-corner tr">Mode <b id="hMode">CUT-AWAY</b><br>Cut <b id="hCut">X = 0.00</b></div>
        <div class="hud-corner bl">Drag: rotate · Scroll: zoom · Right-drag: pan</div>
        <div class="hud-corner br">Crack Dice <b id="hDice">—</b><br>Surface error <b id="hErr">—</b></div>
      </div>
    </div>
    <aside class="side">
      <div class="panel hud">
        <div class="panel-title"><span class="idx">01</span> Specimen <span class="tag" id="nSpec"></span></div>
        <select id="seedSel" aria-label="3D test specimen"></select>
        <div class="row" style="margin-top:10px" id="specInfo"></div>
      </div>
      <div class="panel hud">
        <div class="panel-title"><span class="idx">02</span> Reconstruction</div>
        ${segHTML("mSeg", METHODS3D.map((m) => [m, METHOD[m].label]), st.method)}
        <div class="row" style="margin-top:12px"><span class="dim mono" style="font-size:12px">X-RAY VIEWS</span>${segHTML("vSeg", [[8, "8"], [16, "16"]], st.views)}</div>
      </div>
      <div class="panel hud">
        <div class="panel-title"><span class="idx">03</span> Render</div>
        ${segHTML("rSeg", [["cut", "Cut-away"], ["xray", "X-ray glass"], ["volume", "Volume"]], st.mode)}
        <div class="row" style="margin-top:12px"><span class="dim mono" style="font-size:12px">CUT AXIS</span>${segHTML("aSeg", [["x", "X"], ["y", "Y"], ["z", "Z"]], st.axis)}</div>
        <input type="range" id="cutPos" min="-0.95" max="0.95" step="0.01" value="0" aria-label="Cut position" style="margin-top:8px">
        <div class="row" style="margin-top:6px">
          <label class="toggle"><input type="checkbox" id="autoRot" checked><span class="sw"></span>Auto-rotate</label>
          <label class="toggle"><input type="checkbox" id="scanner" checked><span class="sw"></span>Scanner</label>
        </div>
      </div>
      <div class="panel hud">
        <div class="panel-title"><span class="idx">04</span> Slice at cut <span class="tag" id="sliceTag"></span></div>
        <canvas class="slice-canvas" id="slice"></canvas>
      </div>
      <div class="panel hud">
        <div class="panel-title"><span class="idx">05</span> Metrics <span class="tag">vs ground truth</span></div>
        <div class="readouts" id="metrics"></div>
        <div class="legend-3d" style="margin-top:14px">
          <div><span style="background:#ff5c48"></span>True crack surface (ground truth)</div>
          <div><span style="background:linear-gradient(90deg,#28f0c8,#ffaa28)"></span>Reconstructed crack: within 1 voxel → 3+ voxels off</div>
          <div><span style="background:#9e85ff"></span>Pores (volume mode)</div>
        </div>
      </div>
    </aside>
  </div>`;

  const $ = (s) => root.querySelector(s);
  scene = new SpecimenScene($("#vp"));
  const mine = scene;
  scene.set({ mode: st.mode, axis: st.axis, pos: st.pos, auto: st.auto });

  specs = await getJSON("/api/specimens3d", { cached: false });
  if (scene !== mine) return;                    // user left the page while the list was loading
  $("#nSpec").textContent = `${specs.length} test specimens`;
  $("#seedSel").innerHTML = specs.map((s) => `<option value="${s.seed}">Specimen ${s.seed} · ${s.cracks} crack${s.cracks > 1 ? "s" : ""}</option>`).join("");
  st.seed = st.seed && specs.some((s) => s.seed === st.seed) ? st.seed : specs[0]?.seed;
  $("#seedSel").value = st.seed;

  const seg = (id, key, after) => $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $(id).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    st[key] = isNaN(+b.dataset.v) ? b.dataset.v : +b.dataset.v;
    after();
  });
  seg("#mSeg", "method", load);
  seg("#vSeg", "views", load);
  seg("#rSeg", "mode", view);
  seg("#aSeg", "axis", view);
  $("#seedSel").addEventListener("change", (e) => { st.seed = +e.target.value; load(); });
  const cut = $("#cutPos");
  const fill = () => cut.style.setProperty("--fill", `${((+cut.value + 0.95) / 1.9) * 100}%`);
  cut.addEventListener("input", () => { st.pos = +cut.value; fill(); view(); });
  fill();
  $("#autoRot").addEventListener("change", (e) => { st.auto = e.target.checked; scene.set({ auto: st.auto }); });
  $("#scanner").addEventListener("change", (e) => scene.set({ scanner: e.target.checked }));

  function view() {
    scene.set({ mode: st.mode, axis: st.axis, pos: st.pos });
    $("#hMode").textContent = { cut: "CUT-AWAY", xray: "X-RAY GLASS", volume: "VOLUME" }[st.mode];
    $("#hCut").textContent = `${st.axis.toUpperCase()} = ${st.pos.toFixed(2)}`;
    drawSlice();
  }

  function drawSlice() {
    const s = scene?.slice(st.axis, st.pos);
    if (!s) return;
    drawMu($("#slice"), s.mu, s.n, s.crack, { scale: 3 });
    $("#sliceTag").textContent = `${st.axis.toUpperCase()}-section · ${s.n}×${s.n}`;
  }

  async function load() {
    if (!st.seed) return;
    $("#ld").classList.remove("hide");
    $("#ldmsg").textContent = `LOADING ${METHOD[st.method].label.toUpperCase()} · SPECIMEN ${st.seed}`;
    const spec = specs.find((s) => s.seed === st.seed);
    $("#hSeed").textContent = st.seed;
    $("#hViews").textContent = st.views;
    $("#hMethod").textContent = METHOD[st.method].label;
    $("#specInfo").innerHTML = `<span class="chip crack">${spec.cracks} crack${spec.cracks > 1 ? "s" : ""}</span>
      <span class="chip">${spec.pores} pores</span><span class="chip">${spec.inclusions} inclusions</span>`;
    try {
      const info = await scene.load(st.seed, st.method, st.views);
      const m = spec.metrics[`${st.method}_v${st.views}`];
      $("#hDice").textContent = st.method === "gt" ? "reference" : m ? m.dice_tol.toFixed(3) : "—";
      $("#hErr").textContent = st.method === "gt" ? "—" : info.median != null ? `${info.median.toFixed(2)} vox` : "—";
      const cells = st.method === "gt" ? [["Crack voxels", info.faces ? `${(info.faces / 1000).toFixed(1)}k faces` : "—", ""]] : [
        ["Dice (1px tol)", m ? m.dice_tol.toFixed(3) : "—", ""],
        ["Dice (strict)", m ? m.dice.toFixed(3) : "—", ""],
        ["PSNR", m ? m.psnr.toFixed(1) : "—", "dB"],
        ["Surface err", info.median != null ? info.median.toFixed(2) : "—", "vox"],
      ];
      $("#metrics").innerHTML = cells.map(([k, v, u]) => `<div class="readout"><span class="k">${k}</span><span class="v">${v}<small>${u}</small></span></div>`).join("");
    } catch (e) {
      $("#metrics").innerHTML = `<div class="dim mono">Not available: ${e.message}</div>`;
    }
    drawSlice();
    $("#ld").classList.add("hide");
  }

  view();
  await load();
}

export function unmount() {
  scene?.dispose();
  scene = null;
}
