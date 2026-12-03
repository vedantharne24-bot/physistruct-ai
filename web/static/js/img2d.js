// 2D attenuation images with a cinematic colormap and glowing crack overlays.

// "ice" colormap: black -> deep navy -> steel blue -> cyan-white (for mu / 1.6 in [0, 1])
const STOPS = [
  [0.0, [2, 3, 10]], [0.3, [8, 16, 34]], [0.55, [38, 58, 90]],
  [0.66, [80, 112, 152]], [0.85, [175, 208, 236]], [1.0, [250, 255, 255]],
];
export const LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < STOPS.length - 2 && t > STOPS[k + 1][0]) k++;
    const [t0, c0] = STOPS[k], [t1, c1] = STOPS[k + 1];
    const w = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = c0[c] + (c1[c] - c0[c]) * w;
  }
  return lut;
})();

export const CRACK_RGB = [255, 122, 69];

/** Draw a size x size uint8 image (mu scaled) with optional crack mask into a canvas. */
export function drawMu(canvas, mu, size, crack = null, { glow = true, scale = 2, crackColor = CRACK_RGB } = {}) {
  const W = size * scale;
  if (canvas.width !== W) { canvas.width = W; canvas.height = W; }
  const ctx = canvas.getContext("2d");
  const base = document.createElement("canvas");
  base.width = base.height = size;
  const bctx = base.getContext("2d");
  const img = bctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const v = mu[i] * 3;
    img.data[i * 4] = LUT[v]; img.data[i * 4 + 1] = LUT[v + 1]; img.data[i * 4 + 2] = LUT[v + 2]; img.data[i * 4 + 3] = 255;
  }
  bctx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.clearRect(0, 0, W, W);
  ctx.drawImage(base, 0, 0, W, W);
  if (crack) overlayCracks(ctx, crack, size, W, { glow, color: crackColor });
}

export function overlayCracks(ctx, crack, size, W, { glow = true, color = CRACK_RGB } = {}) {
  const m = document.createElement("canvas");
  m.width = m.height = size;
  const mctx = m.getContext("2d");
  const img = mctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    if (crack[i]) { img.data[i * 4] = color[0]; img.data[i * 4 + 1] = color[1]; img.data[i * 4 + 2] = color[2]; img.data[i * 4 + 3] = 255; }
  }
  mctx.putImageData(img, 0, 0);
  ctx.save();
  if (glow) {
    ctx.globalCompositeOperation = "lighter";
    ctx.filter = `blur(${Math.max(2, W / size * 1.6)}px)`;
    ctx.globalAlpha = 0.9;
    ctx.drawImage(m, 0, 0, W, W);
    ctx.filter = "none";
  }
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 0.95;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(m, 0, 0, W, W);
  ctx.restore();
}

/** Grayscale-to-cyan heat rendering for a sinogram (views x det), stretched to canvas. */
export function drawSinogram(canvas, data, views, det, rowsVisible = views) {
  canvas.width = det; canvas.height = views;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(det, views);
  for (let v = 0; v < views; v++) {
    for (let d = 0; d < det; d++) {
      const i = v * det + d, o = i * 4;
      if (v >= rowsVisible) { img.data[o + 3] = 0; continue; }
      const t = data[i] / 255;
      img.data[o] = 20 + 200 * t * t; img.data[o + 1] = 40 + 200 * t; img.data[o + 2] = 70 + 185 * Math.sqrt(t); img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export function blank(canvas, text = "AWAITING DATA") {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  canvas.dataset.empty = text;
}
