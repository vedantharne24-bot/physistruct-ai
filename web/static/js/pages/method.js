// Method: animated pipeline, the physics as equations, comparison with alternatives, honest limits.
import katex from "/vendor/katex/dist/katex.mjs";
import { getJSON } from "../api.js";

const tex = (s, display = true) => katex.renderToString(s, { displayMode: display, throwOnError: false });

const FLOW = `
<svg viewBox="0 0 1200 300" role="img" aria-label="PhysiStruct pipeline: X-ray scan, measurements, neural field, rendered projections and physics losses, with gradients flowing back to the network">
  <defs>
    <linearGradient id="beam" x1="0" x2="1"><stop offset="0" stop-color="#2ef2ff" stop-opacity=".9"/><stop offset="1" stop-color="#8f7bff" stop-opacity=".25"/></linearGradient>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 10 5 0 10z" fill="#2ef2ff"/></marker>
    <marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 10 5 0 10z" fill="#ff7a45"/></marker>
    <style>
      .lbl{font:500 12px 'JetBrains Mono';fill:#9fb4cf;letter-spacing:.08em}
      .ttl{font:700 13px 'Orbitron';fill:#e8f3ff;letter-spacing:.1em}
      .flow{stroke:#2ef2ff;stroke-width:2;fill:none;stroke-dasharray:6 8;animation:dash 1.2s linear infinite}
      .back{stroke:#ff7a45;stroke-width:2;fill:none;stroke-dasharray:6 8;animation:dash 1.2s linear infinite reverse}
      @keyframes dash{to{stroke-dashoffset:-28}}
      .ray{stroke:url(#beam);stroke-width:1.4}
      .pulse{animation:pl 2.4s ease-in-out infinite}
      @keyframes pl{50%{opacity:.35}}
    </style>
  </defs>
  <!-- 1 scan -->
  <rect x="30" y="100" width="16" height="100" rx="4" fill="#dffcff" class="pulse"/>
  ${Array.from({ length: 9 }, (_, i) => `<line class="ray" x1="46" y1="${108 + i * 10.5}" x2="210" y2="${108 + i * 10.5}"/>`).join("")}
  <circle cx="128" cy="150" r="46" fill="#1a2436" stroke="#5f7690"/>
  <path d="M108 126l14 18-8 12 18 14" stroke="#ff7a45" stroke-width="3" fill="none" stroke-linecap="round"/>
  <rect x="210" y="100" width="10" height="100" rx="3" fill="#8f7bff"/>
  <text x="125" y="236" text-anchor="middle" class="ttl">SPARSE SCAN</text>
  <text x="125" y="256" text-anchor="middle" class="lbl">8–16 views</text>
  <path class="flow" d="M232 150h56" marker-end="url(#arr)"/>
  <!-- 2 sinogram -->
  <rect x="296" y="95" width="130" height="110" rx="8" fill="#07101e" stroke="#2ef2ff" stroke-opacity=".4"/>
  ${Array.from({ length: 10 }, (_, i) => `<path d="M304 ${104 + i * 10} q30 ${(i % 2 ? -1 : 1) * 8} 60 0 t60 0" stroke="rgba(46,242,255,${0.25 + (i % 3) * 0.2})" fill="none"/>`).join("")}
  <text x="361" y="236" text-anchor="middle" class="ttl">MEASURED p</text>
  <text x="361" y="256" text-anchor="middle" class="lbl">−ln(I / I₀)</text>
  <!-- 3 neural field -->
  <rect x="520" y="70" width="170" height="160" rx="12" fill="#0a1426" stroke="#8f7bff" stroke-opacity=".6"/>
  ${[0, 1, 2].map((c) => [0, 1, 2, 3].map((r) => `<circle cx="${560 + c * 45}" cy="${100 + r * 34}" r="7" fill="#8f7bff" opacity=".85"/>`).join("")).join("")}
  ${[0, 1].map((c) => [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((r2) => `<line x1="${567 + c * 45}" y1="${100 + r * 34}" x2="${598 + c * 45}" y2="${100 + r2 * 34}" stroke="#8f7bff" stroke-opacity=".18"/>`).join("")).join("")).join("")}
  <text x="605" y="256" text-anchor="middle" class="ttl">NEURAL FIELD μθ(x)</text>
  <text x="470" y="140" text-anchor="middle" class="lbl">(x, y, z)</text>
  <path class="flow" d="M455 150h58" marker-end="url(#arr)"/>
  <!-- 4 render + losses -->
  <path class="flow" d="M698 150h70" marker-end="url(#arr)"/>
  <rect x="776" y="95" width="150" height="110" rx="8" fill="#07101e" stroke="#2ef2ff" stroke-opacity=".4"/>
  <text x="851" y="140" text-anchor="middle" class="lbl">∫ μ ds along</text><text x="851" y="160" text-anchor="middle" class="lbl">every ray</text>
  <text x="851" y="236" text-anchor="middle" class="ttl">RENDERED p̂</text>
  <path class="flow" d="M934 150h58" marker-end="url(#arr)"/>
  <rect x="1000" y="80" width="170" height="140" rx="12" fill="#1a0f0a" stroke="#ff7a45" stroke-opacity=".6"/>
  <text x="1085" y="112" text-anchor="middle" class="ttl" style="fill:#ffb08a">LOSS</text>
  <text x="1085" y="138" text-anchor="middle" class="lbl">Poisson(p̂, p)</text>
  <text x="1085" y="158" text-anchor="middle" class="lbl">+ TV + phases</text>
  <text x="1085" y="178" text-anchor="middle" class="lbl">+ support</text>
  <text x="1085" y="202" text-anchor="middle" class="lbl" style="fill:#ffb08a">∇θ</text>
  <path class="back" d="M1085 222 C1085 290 605 300 605 236" marker-end="url(#arrB)"/>
  <text x="845" y="290" text-anchor="middle" class="lbl" style="fill:#ffb08a">gradients update the network · 2,000 steps · ~45 s</text>
</svg>`;

export async function mount(root) {
  let S = {};
  try { S = await getJSON("/api/summary"); } catch { /* charts optional */ }
  const ab = S.ablation ?? {};
  const eff = (m) => ab[m] && ab.physistruct ? `${(ab.physistruct[0] - ab[m][0] >= 0 ? "−" : "+")}${Math.abs(ab.physistruct[0] - ab[m][0]).toFixed(3)} Dice without it` : "";
  const cards = [
    ["Beer–Lambert forward model", String.raw`p(\theta,t)=\int \mu\big(t\,\mathbf n_\theta + s\,\mathbf d_\theta\big)\,ds \;\approx\; \sum_k \mu(\mathbf x_k)\,\Delta s`,
      "The network is never shown an image. It only ever sees simulated X-ray measurements, computed exactly like a real scanner would measure them.", ""],
    ["Poisson photon statistics", String.raw`\mathcal L_{\text{data}} = 2\,\mathbb E\big[e^{-\hat p} + t\,\hat p - t + t\ln t\big],\quad t=e^{-p}`,
      "Detectors count photons. Rays that pass through more material carry fewer photons and are noisier, so they are trusted less.",
      ab.abl_mse ? `Switching to plain MSE: ${ab.abl_mse[0].toFixed(3)} vs ${ab.physistruct?.[0].toFixed(3)} Dice` : ""],
    ["Piecewise-homogeneous materials", String.raw`\mathcal L_{TV} = \mathbb E\,\big\|\nabla \mu(\mathbf x)\big\|_1`,
      "Real parts are made of uniform materials. The L1 penalty removes streaks and noise but keeps sharp crack edges.", eff("abl_no_tv")],
    ["Known material phases", String.raw`\mathcal L_{mat} = \mathbb E\,\min_k \big(\mu(\mathbf x)-\mu_k\big)^2,\quad \mu_k\in\{0,\ \mu_{\text{matrix}},\ \mu_{\text{incl}}\}`,
      "The inspected material is known, so every point should be air, matrix or inclusion. Cracks are air.", eff("abl_no_mat")],
    ["Air outside the specimen", String.raw`\mathcal L_{sup} = \mathbb E_{\mathbf x\notin\Omega}\,\mu(\mathbf x)^2`,
      "Nothing attenuates outside the part. A simple constraint that removes a large family of wrong solutions.", eff("abl_no_sup")],
    ["Hybrid: learned prior + physics", String.raw`\mu_\theta \xleftarrow{\text{warm start}} \mathrm{UNet}(\mathrm{FBP}(p)),\qquad \mathcal L = \mathcal L_{\text{physics}} + \lambda_a\,\mathbb E\big(\mu_\theta-\mu_{\text{UNet}}\big)^2`,
      "When labelled data exists, a U-Net estimate starts the field; the physics fit then keeps the result consistent with the actual measurements.", ""],
  ];
  const v = S.views?.dice_tol ?? {}, nz = S.noise?.dice_tol ?? {};
  const f = (x) => (x == null ? "—" : x.toFixed(2));
  root.innerHTML = `
  <div class="section-head" style="margin-top:0"><div><div class="kicker">How it works</div><h2>Method</h2></div>
    <p>A neural field fitted to one scan's measurements through the physics of X-ray attenuation.</p></div>
  <div class="panel hud flow">${FLOW}</div>
  <div class="section-head"><h2>The physics, as losses</h2><p>Each term encodes something we know about X-rays or materials.</p></div>
  <div class="eq-grid">${cards.map(([t, e, d, x]) => `<div class="panel hud eq-card"><h3>${t}</h3><div class="eq">${tex(e)}</div><p>${d}</p>${x ? `<div class="effect"><span class="chip warn">${x}</span></div>` : ""}</div>`).join("")}</div>
  <div class="section-head"><h2>Compared with the alternatives</h2><p>Crack Dice at 16 views unless stated (test specimens).</p></div>
  <div class="panel hud" style="overflow-x:auto">
    <table class="compare-tbl">
      <tr><th></th><th>FBP</th><th>SART+TV</th><th>U-Net (supervised)</th><th class="ours">PhysiStruct</th><th class="ours">Hybrid</th></tr>
      <tr><td>Labelled training data needed</td><td class="yes">none</td><td class="yes">none</td><td class="no">2,000 specimens</td><td class="yes">none</td><td class="partial">U-Net's</td></tr>
      <tr><td>Result consistent with the measurements</td><td class="partial">approx.</td><td class="yes">yes</td><td class="no">not enforced</td><td class="yes">yes</td><td class="yes">yes</td></tr>
      <tr><td>Crack Dice, 16 views (in-distribution)</td><td>${f(v.fbp?.["16"]?.[0])}</td><td>${f(v.sart_tv?.["16"]?.[0])}</td><td>${f(v.unet16?.["16"]?.[0])}</td><td>${f(v.physistruct?.["16"]?.[0])}</td><td>${f(v.hybrid?.["16"]?.[0])}</td></tr>
      <tr><td>Crack Dice under unseen heavy noise (I₀ = 10³)</td><td>${f(nz.fbp?.["1e3"]?.[0])}</td><td>${f(nz.sart_tv?.["1e3"]?.[0])}</td><td>${f(nz.unet16?.["1e3"]?.[0])} <span class="dim">(16-view model)</span></td><td>${f(nz.physistruct?.["1e3"]?.[0])}</td><td>${f(nz.hybrid?.["1e3"]?.[0])}</td></tr>
      <tr><td>Time per 2D specimen</td><td>&lt; 0.1 s</td><td>~1 s</td><td>&lt; 0.1 s (+ ~30 min training)</td><td>~45 s</td><td>~50 s</td></tr>
    </table>
  </div>
  <div class="section-head"><h2>Honest limits</h2></div>
  <div class="eq-grid">
    <div class="panel hud eq-card"><h3>When training data matches</h3><p>A supervised U-Net trained on thousands of specimens from the same distribution is more accurate. PhysiStruct's value is needing no such data and staying consistent with the measurements.</p></div>
    <div class="panel hud eq-card"><h3>Sub-pixel cracks</h3><p>1-pixel-wide cracks at 8–16 noisy views sit near the information limit of the data. They are often fragmented or missed.</p></div>
    <div class="panel hud eq-card"><h3>Synthetic scanner</h3><p>Parallel-beam geometry and simulated specimens. Real scanners add cone-beam geometry, beam hardening and scatter: the next step.</p></div>
  </div>`;
}

export function unmount() {}
