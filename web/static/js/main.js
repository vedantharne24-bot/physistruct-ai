// PhysiStruct AI - single-page app router
import { getJSON } from "./api.js";

const routes = {
  overview: () => import("./pages/overview.js"),
  scan: () => import("./pages/scanlab.js"),
  inspector: () => import("./pages/inspector.js"),
  benchmark: () => import("./pages/benchmark.js"),
  method: () => import("./pages/method.js"),
};

const PAGE_FILES = { overview: "overview.js", scan: "scanlab.js", inspector: "inspector.js", benchmark: "benchmark.js", method: "method.js" };

const view = document.getElementById("view");
let current = null;
let navToken = 0;

// A network blip (e.g. Wi-Fi or projector change: ERR_NETWORK_CHANGED) can make a page module fail
// to load, and a failed import would leave the page blank. Retry once, then reload the whole page
// (resets the module cache), and if that already happened just now, show a clear message.
async function loadPage(route) {
  try {
    return await routes[route]();
  } catch (e) {
    console.warn("page load failed, retrying", e);
    await new Promise((r) => setTimeout(r, 700));
    try {
      return await import(`./pages/${PAGE_FILES[route]}?retry=${Date.now()}`);
    } catch (e2) {
      let last = 0, serverUp = false;
      try { last = +sessionStorage.getItem("psReload") || 0; } catch {}
      try { serverUp = (await fetch("/api/summary", { cache: "no-store" })).ok; } catch {}
      if (serverUp && Date.now() - last > 15000) {
        try { sessionStorage.setItem("psReload", String(Date.now())); } catch {}
        location.reload();
        return null;
      }
      view.innerHTML = `<div class="panel hud" style="max-width:560px;margin:80px auto;text-align:center">
        <h2 style="margin-top:0">Couldn't load this page</h2>
        <p class="muted">Check that the server window (<span class="mono">python server.py</span>) is still open, then reload.</p>
        <button class="btn btn-primary" onclick="location.reload()">Reload</button></div>`;
      return null;
    }
  }
}

async function navigate() {
  const name = (location.hash.replace(/^#\/?/, "") || "overview").split("?")[0];
  const route = routes[name] ? name : "overview";
  const token = ++navToken;
  document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === route));
  if (current?.unmount) {
    try { current.unmount(); } catch (e) { console.error(e); }
  }
  current = null;
  view.innerHTML = "";
  const mod = await loadPage(route);
  if (!mod || token !== navToken) return;               // failed, or user navigated again meanwhile
  const page = document.createElement("div");
  page.className = "page";
  view.appendChild(page);
  current = mod;
  await mod.mount(page);
  view.focus({ preventScroll: true });
  window.scrollTo({ top: 0 });
}

window.addEventListener("hashchange", navigate);
navigate();

// status chip: server + GPU link
(async () => {
  const el = document.getElementById("status");
  try {
    const s = await getJSON("/api/summary");
    el.classList.add("ok");
    el.querySelector(".status-text").textContent = `ONLINE · ${s.n2d} + ${s.n3d ?? 0} SPECIMENS`;
  } catch {
    el.querySelector(".status-text").textContent = "OFFLINE";
  }
})();
