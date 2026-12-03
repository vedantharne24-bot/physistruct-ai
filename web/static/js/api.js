// API helpers
const cache = new Map();

export async function getJSON(url, { cached = true } = {}) {
  if (cached && cache.has(url)) return cache.get(url);
  const p = fetch(url).then(async (r) => {
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.json();
  });
  if (cached) cache.set(url, p);
  try { return await p; } catch (e) { cache.delete(url); throw e; }
}

export async function getBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return { data: new Uint8Array(await r.arrayBuffer()), headers: r.headers };
}

export function b64ToU8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function u8ToB64(u8) {
  let s = "";
  const chunk = 0x8000;
  for (let i = 0; i < u8.length; i += chunk) s += String.fromCharCode.apply(null, u8.subarray(i, i + chunk));
  return btoa(s);
}

export function scanSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return new WebSocket(`${proto}://${location.host}/ws/scan`);
}

export const METHOD = {
  gt: { label: "Ground truth", color: "#ff7a45" },
  physistruct: { label: "PhysiStruct", color: "#2ef2ff" },
  hybrid: { label: "PhysiStruct-Hybrid", color: "#ff5c7a" },
  plain_inr: { label: "Plain INR", color: "#eb6834" },
  unet16: { label: "U-Net (16-view)", color: "#3dcc6a" },
  unet_mixed: { label: "U-Net (mixed)", color: "#8f7bff" },
  sart_tv: { label: "SART+TV", color: "#1baf7a" },
  sart: { label: "SART", color: "#eda100" },
  fbp: { label: "FBP", color: "#e87ba4" },
};
