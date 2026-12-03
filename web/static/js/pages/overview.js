// Overview: hero with the live 3D specimen, headline numbers from the real results, pipeline.
import { getJSON } from "../api.js";
import { SpecimenScene } from "../scene3d.js";

let scene = null;

const ICONS = {
  xray: `<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4" y="18" width="7" height="12" rx="1.5"/><path d="M11 21h6M11 24h9M11 27h6"/><circle cx="29" cy="24" r="7"/><path d="M40 12v24M44 12v24" stroke-dasharray="2 3"/></svg>`,
  sino: `<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="5" y="7" width="38" height="34" rx="3"/><path d="M5 30c8-16 14-16 19 0s11 16 19 0M5 18c8 16 14 16 19 0s11-16 19 0" opacity=".8"/></svg>`,
  field: `<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="8" cy="14" r="3"/><circle cx="8" cy="34" r="3"/><circle cx="24" cy="10" r="3"/><circle cx="24" cy="24" r="3"/><circle cx="24" cy="38" r="3"/><circle cx="40" cy="24" r="3"/><path d="M11 14l10-4M11 14l10 10M11 34l10-10M11 34l10 4M27 10l10 13M27 24h10M27 38l10-13"/></svg>`,
  physics: `<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.6"><ellipse cx="24" cy="24" rx="19" ry="7"/><ellipse cx="24" cy="24" rx="19" ry="7" transform="rotate(60 24 24)"/><ellipse cx="24" cy="24" rx="19" ry="7" transform="rotate(120 24 24)"/><circle cx="24" cy="24" r="2.5" fill="currentColor"/></svg>`,
  crack: `<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="24" cy="24" r="18"/><path d="M14 16l8 7-4 6 9 7 5-4" stroke="#ff7a45" stroke-width="2.2" stroke-linecap="round"/></svg>`,
};

function countUp(el, to, { decimals = 3, prefix = "", suffix = "", ms = 1400 } = {}) {
  const t0 = performance.now();
  const tick = (t) => {
    const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3);
    el.textContent = `${prefix}${(to * e).toFixed(decimals)}${suffix}`;
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

export async function mount(root) {
  root.innerHTML = `
    <section class="hero">
      <div>
        <div class="kicker">Non-destructive testing · Sparse-view X-ray CT</div>
        <h1><span class="grad">PhysiStruct</span><br>AI</h1>
        <p class="lead">Physics-informed neural fields that reveal hidden micro-fractures inside a material
          from a handful of X-rays. No training data. No cutting. Every result consistent with the physics of the scan.</p>
        <div class="row">
          <a class="btn btn-primary btn-big" href="#/scan">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 3v4M12 17v4M3 12h4M17 12h4"/></svg>
            Launch Scan Lab</a>
          <a class="btn btn-big" href="#/inspector">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M12 12l9-5M12 12v10M12 12L3 7"/></svg>
            Inspect in 3D</a>
        </div>
        <div class="row" style="margin-top:28px; gap:10px">
          <span class="chip">Beer–Lambert forward model</span><span class="chip">Poisson photon noise</span>
          <span class="chip">Neural field · grid encoding</span><span class="chip crack">Crack surfaces in 3D</span>
        </div>
      </div>
      <div class="viewport" id="hero3d">
        <div class="loader" id="heroLoader"><div><div class="spinner"></div><div class="msg">RECONSTRUCTING SPECIMEN</div></div></div>
        <div class="hud-overlay">
          <div class="hud-corner tl">Specimen <b id="heroSeed">—</b> · 8 X-ray views</div>
          <div class="hud-corner tr">Reconstruction <b>PhysiStruct</b></div>
          <div class="hud-corner bl">Drag to rotate</div>
          <div class="hud-corner br">Crack Dice <b id="heroDice">—</b></div>
        </div>
      </div>
    </section>

    <section class="stats" id="stats"></section>

    <div class="section-head"><h2>How it works</h2><p>One specimen, one scan, one neural field fitted to it, in about 45 seconds.</p></div>
    <section class="pipeline">
      ${[
        ["01", "xray", "Sparse X-ray scan", "8–16 projections instead of hundreds: faster, cheaper, lower dose."],
        ["02", "sino", "Measurements", "Each ray records how much the material attenuates it (Beer–Lambert)."],
        ["03", "field", "Neural field", "A network maps every point (x, y, z) to its attenuation μ."],
        ["04", "physics", "Physics losses", "Poisson photon statistics, homogeneous materials, known phases, air outside."],
        ["05", "crack", "Crack map", "Low-attenuation sheets inside the material are the cracks."],
      ].map(([n, ic, t, d]) => `<div class="panel step hud"><div class="num">${n}</div>${ICONS[ic]}<h3>${t}</h3><p>${d}</p></div>`).join("")}
    </section>`;

  // headline numbers, computed from the real result files
  try {
    const s = await getJSON("/api/summary");
    const v = s.views.dice_tol;
    const at = (m, V) => v[m]?.[String(V)]?.[0];
    const classical = ["fbp", "sart", "sart_tv", "plain_inr"];
    const best16 = Math.max(...classical.map((m) => at(m, 16) ?? 0));
    const ours16 = at("physistruct", 16);
    const v3 = s.views3d?.dice_tol;
    const ours3 = v3?.physistruct?.["8"]?.[0], best3 = Math.max(...classical.map((m) => v3?.[m]?.["8"]?.[0] ?? 0));
    const nz = s.noise?.dice_tol;
    const noiseOurs = nz?.physistruct?.["1e3"]?.[0], noiseBest = Math.max(...classical.map((m) => nz?.[m]?.["1e3"]?.[0] ?? 0));
    const cards = [
      ["cyan", ours16, 3, "", `Crack Dice at 16 views (2D, ${s.n2d} test specimens). Best training-free baseline: ${best16.toFixed(3)}; a supervised U-Net trained on 2,000 labelled specimens: ${(at("unet16", 16) ?? NaN).toFixed(3)}.`],
      ["cyan", ours3, 3, "", `Crack Dice at 8 views in 3D (${s.n3d} specimens). Best baseline: ${best3.toFixed(3)}.`],
      ["crack", noiseOurs / noiseBest, 1, "×", `More crack found than the best training-free baseline under heavy photon noise (I₀ = 10³). A U-Net not trained for that noise collapses to ${(nz?.unet16?.["1e3"]?.[0] ?? NaN).toFixed(2)}.`],
      ["cyan", 0, 0, "", `Training specimens required. The network is fitted to each scan's own measurements.`],
    ];
    const el = root.querySelector("#stats");
    el.innerHTML = cards.map(([c, , , , d], i) => `<div class="panel stat hud"><div class="kicker">${["2D accuracy", "3D accuracy", "Noise robustness", "Labelled data"][i]}</div>
      <div class="big ${c}" data-i="${i}">0</div><p>${d}</p></div>`).join("");
    cards.forEach(([, val, dec, suf], i) => countUp(el.querySelector(`[data-i="${i}"]`), val, { decimals: dec, suffix: suf }));
  } catch (e) { console.warn(e); }

  // hero 3D specimen
  const host = root.querySelector("#hero3d");
  scene = new SpecimenScene(host, { hero: true });
  const mine = scene;
  try {
    const specs = await getJSON("/api/specimens3d");
    const pick = specs.find((s) => s.seed === 4000) ?? specs[0];
    if (pick && scene === mine) {                // still on this page (not left meanwhile)
      root.querySelector("#heroSeed").textContent = pick.seed;
      const m = pick.metrics["physistruct_v8"];
      root.querySelector("#heroDice").textContent = m ? m.dice_tol.toFixed(3) : "—";
      await scene.load(pick.seed, "physistruct", 8);
    }
  } catch (e) { console.warn(e); }
  root.querySelector("#heroLoader")?.classList.add("hide");
}

export function unmount() {
  scene?.dispose();
  scene = null;
}
