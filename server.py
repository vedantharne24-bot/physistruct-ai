"""PhysiStruct AI - web demo server (FastAPI).

    python server.py            ->  http://127.0.0.1:8000

Serves the futuristic frontend in web/ (all libraries vendored, works offline)
and a small API on top of the project's results:

  GET  /api/summary                 aggregated experiment results for the charts
  GET  /api/specimens2d             2D test specimens
  GET  /api/recon2d                 one 2D reconstruction (mu + detected cracks + metrics)
  GET  /api/specimens3d             3D test specimens with per-method metrics
  GET  /api/volume3d                raw uint8 volume (mu or crack mask) for GPU volume rendering
  GET  /api/mesh3d                  crack surfaces as .glb (colored by error vs the truth)
  GET  /api/specimen_image          background specimen for the drawing canvas
  WS   /ws/scan                     live scan: simulate -> FBP, SART+TV, U-Net -> PhysiStruct (streamed),
                                    each with a chi2 physics check and a crack report; every scan is saved
  GET  /api/scans                   saved scans (newest first)
  GET  /api/scans/{id}              one saved scan, for replay
  GET  /api/scans/{id}/report.png   its one-page inspection report
"""

import asyncio
import base64
import datetime
import json
import copy
import io
import json
import math
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from scipy import ndimage

from physistruct.baselines import fbp, sirt_tv
from physistruct.ct import add_poisson_noise, forward_project, make_angles
from physistruct.data import load_sample, sample_path
from physistruct.metrics import LOCAL_SIGMA, eval_region, evaluate, evaluate_mask, segment_cracks
from physistruct.report import crack_report, render_inspection_png
from physistruct.phantoms import generate_phantom_2d
from physistruct.train import fit_inr
from physistruct.utils import PROJECT_ROOT, get_device, i0_tag, load_config, split_seeds

WEB = PROJECT_ROOT / "web"
RES = PROJECT_ROOT / "results"
DEVICE = get_device()
CFG2 = load_config("configs/default_2d.yaml")
CFG3 = load_config("configs/default_3d.yaml")
PHYS2 = load_config("configs/physistruct_2d.yaml")
MU_SCALE = 1.6                         # attenuation -> uint8 scaling (mu / 1.6 * 255)

app = FastAPI(title="PhysiStruct AI")


@app.middleware("http")
async def no_cache_app_files(request, call_next):
    """The app's own files change during development; libraries in /vendor may be cached."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/vendor", StaticFiles(directory=WEB / "node_modules"), name="vendor")
app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


# ------------------------------------------------------------------ helpers
def _yaml(path, default=None):
    p = PROJECT_ROOT / path
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else default


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _mu_u8(mu):
    return (np.clip(mu / MU_SCALE, 0, 1) * 255).astype(np.uint8)


def _csv(name):
    p = RES / name
    return pd.read_csv(p, dtype={"I0": str}) if p.exists() else pd.DataFrame()


def _nearest(table, V):
    return table[min(table, key=lambda k: abs(int(k) - V))]


BASE_TUNED = _yaml("configs/baselines_tuned.yaml", {})
UNET_THR = _yaml("results/tune/unet_thresholds.yaml", {})
THR3D = _yaml("configs/thresholds_3d.yaml", {})
PROB_METHODS = {"unet16", "unet_mixed"}
LOCAL_THR = _yaml("results/tune/texture_thresholds.yaml", {})      # scripts/texture_detector.py
SCANS = RES / "scans"
FOV_MM = float(CFG2.get("report", {}).get("field_of_view_mm", 20.0))


def baseline_setting(method, V):
    t = _nearest(BASE_TUNED[method], V)
    return t["params"], t["threshold"]


def phys_threshold(V):
    b = _yaml(f"results/tune/physistruct_v{V}_best.yaml") or _yaml("results/tune/physistruct_best.yaml")
    return b["threshold"] if b else 0.9


def thr3d(method, V):
    t = THR3D.get(method, 0.5)
    return float(_nearest(t, V)) if isinstance(t, dict) else float(t)


# ------------------------------------------------------------------ summary
def _agg(df, key, by, methods):
    out = {}
    for m in methods:
        g = df[df.method == m].groupby(by)[key]
        if len(g):
            out[m] = {str(k): [round(float(v.mean()), 4), round(float(v.sem()), 4) if len(v) > 1 else 0.0]
                      for k, v in g}
    return out


@app.get("/api/summary")
def summary():
    df = _csv("experiments_test.csv")
    d3 = _csv("experiments3d_test.csv")
    det = _csv("detection_test.csv")
    main = ["fbp", "sart", "sart_tv", "plain_inr", "unet16", "unet_mixed", "physistruct", "hybrid"]
    res = {"methods": main}
    ood = _csv("experiments_ood.csv")
    if len(ood):
        res["ood"] = {s: {str(V): {m: [round(float(g.dice_tol.mean()), 4), round(float(g.dice_tol.sem()), 4)]
                                   for m, g in dv.groupby("method")}
                          for V, dv in ds.groupby("views")} for s, ds in ood.groupby("set")}
    tex = _csv("experiments_texture.csv")                # scripts/texture_detector.py (E9)
    if len(tex):
        res["texture"] = {s: {str(V): {m: [round(float(g.dice_global.mean()), 4), round(float(g.dice_texture.mean()), 4)]
                                       for m, g in dv.groupby("method")}
                              for V, dv in ds.groupby("views")} for s, ds in tex.groupby("set")}
    rep = _csv("crack_reports.csv")                      # scripts/crack_report_eval.py (E10)
    if len(rep):
        res["crack_report"] = {str(V): {m: {"count_ok": round(float(g.count_ok.mean()), 3),
                                            "len_err": round(float(g.len_rel_err.median()), 3)}
                                        for m, g in dv.groupby("method")} for V, dv in rep.groupby("views")}
    cons = _csv("consistency.csv")                       # scripts/consistency.py
    if len(cons):
        cons = cons[(cons.views == 16) & (cons.I0.astype(float) == 1e4)]
        res["consistency"] = {g: {m: round(float(gm.chi2.mean()), 3) for m, gm in dg.groupby("method")}
                              for g, dg in cons.groupby("group")}
    if len(df):
        e1 = df[df.I0 == "1e4"]
        res["views"] = {k: _agg(e1, k, "views", main) for k in ("dice_tol", "dice", "psnr", "ssim")}
        e2 = df[df.views == 16]
        res["noise"] = {k: _agg(e2, k, "I0", main) for k in ("dice_tol", "psnr")}
        abl = ["physistruct", "abl_no_sup", "abl_no_tv", "abl_no_mat", "abl_poisson_only", "abl_mse", "plain_inr"]
        e3 = df[(df.views == 16) & (df.I0 == "1e4")]
        res["ablation"] = {m: [round(float(e3[e3.method == m].dice_tol.mean()), 4),
                               round(float(e3[e3.method == m].dice_tol.std()), 4)]
                           for m in abl if (e3.method == m).any()}
        enc = ["physistruct", "enc_fourier10", "enc_fourier5", "enc_siren"]
        e4 = e3[e3.seed.isin(range(2000, 2005))]
        res["encoding"] = {m: round(float(e4[e4.method == m].dice_tol.mean()), 4)
                           for m in enc if (e4.method == m).any()}
    if len(d3):
        res["views3d"] = {k: _agg(d3, k, "views", ["fbp", "sart", "sart_tv", "plain_inr", "physistruct"])
                          for k in ("dice_tol", "dice", "psnr", "ssim")}
        res["n3d"] = int(d3.seed.nunique())
    if len(det):
        res["detection"] = {m: {str(V): {str(w): round(float(g.detected.mean()), 3)
                                         for w, g in dv.groupby("width_px")}
                                for V, dv in dm.groupby("views")} for m, dm in det.groupby("method")}
    res["n2d"] = int(df.seed.nunique()) if len(df) else 0
    return JSONResponse(res)


# ------------------------------------------------------------------ 2D
@app.get("/api/specimens2d")
def specimens2d():
    out = []
    for s in split_seeds(CFG2, "test"):
        meta = load_sample(CFG2, "test", s)["meta"]
        out.append({"seed": s, "cracks": [c["width_px"] for c in meta["cracks"]],
                    "pores": len(meta["pores"]), "inclusions": len(meta["inclusions"])})
    return out


@lru_cache(maxsize=64)
def _sample2d(seed):
    return load_sample(CFG2, "test", seed)


@app.get("/api/recon2d")
def recon2d(seed: int, method: str = "physistruct", views: int = 16, I0: str = "1e4"):
    smp = _sample2d(seed)
    region = eval_region(smp["object"], CFG2["eval"]["edge_erode_px"])
    if method == "gt":
        return {"mu": _b64(_mu_u8(smp["mu"])), "crack": _b64((smp["crack"] & region).astype(np.uint8)),
                "size": int(smp["mu"].shape[0]), "metrics": {}}
    path = RES / f"recons/test/{method}/{seed}_v{views}_I{I0}.npy"
    if not path.exists():
        raise HTTPException(404, "no reconstruction for this setting")
    mu = np.load(path).astype(np.float32)
    df = _csv("experiments_test.csv")
    row = df[(df.method == method) & (df.seed == seed) & (df.views == views) & (df.I0 == I0)]
    metrics = {k: round(float(row[k].iloc[0]), 4) for k in ("dice_tol", "dice", "psnr", "ssim", "threshold")
               if len(row) and k in row}
    thr = metrics.get("threshold", 0.5)
    if method in PROB_METHODS:
        prob = np.load(RES / f"recons/test/{method}_prob/{seed}_v{views}_I{I0}.npy").astype(np.float32)
        crack = (prob > thr) & region
    else:
        crack = segment_cracks(mu, region, 1.0, thr, CFG2["eval"]["min_crack_size"])
    return {"mu": _b64(_mu_u8(mu)), "crack": _b64(crack.astype(np.uint8)), "size": int(mu.shape[0]),
            "metrics": metrics}


# ------------------------------------------------------------------ 3D
@lru_cache(maxsize=8)
def _sample3d(seed):
    return load_sample(CFG3, "test", seed)


@lru_cache(maxsize=64)
def _meta3d(seed):
    """Only the small metadata record of a 3D phantom (np.load reads npz members lazily)."""
    with np.load(sample_path(CFG3, "test", seed), allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


@app.get("/api/specimens3d")
def specimens3d():
    d3 = _csv("experiments3d_test.csv")
    out = []
    for s in split_seeds(CFG3, "test"):
        if not (RES / f"recons3d/test/physistruct/{s}_v8_I1e4.npy").exists():
            continue
        meta = _meta3d(s)
        rows = d3[d3.seed == s]
        metrics = {f"{r.method}_v{r.views}": {"dice_tol": round(r.dice_tol, 3), "dice": round(r.dice, 3),
                                              "psnr": round(r.psnr, 2)} for r in rows.itertuples()}
        out.append({"seed": s, "cracks": len(meta["cracks"]), "pores": len(meta["pores"]),
                    "inclusions": len(meta["inclusions"]), "metrics": metrics})
    return out


@lru_cache(maxsize=24)
def _volume(seed, method, views):
    smp = _sample3d(seed)
    region = eval_region(smp["object"], CFG3["eval"]["edge_erode_px"])
    if method == "gt":
        return smp["mu"].astype(np.float32), smp["crack"] & region
    path = RES / f"recons3d/test/{method}/{seed}_v{views}_I1e4.npy"
    if not path.exists():
        raise HTTPException(404, "no 3D reconstruction for this setting")
    mu = np.load(path).astype(np.float32)
    crack = segment_cracks(mu, region, 1.0, thr3d(method, views), CFG3["eval"]["min_crack_size"])
    return mu, crack & ~smp["ignore"]


@app.get("/api/volume3d")
def volume3d(seed: int, method: str = "physistruct", views: int = 8, kind: str = "mu"):
    """Raw uint8 bytes in C order [z][y][x] (x fastest), i.e. Data3DTexture layout."""
    mu, crack = _volume(seed, method, views)
    data = _mu_u8(mu) if kind == "mu" else (crack.astype(np.uint8) * 255)
    return Response(content=np.ascontiguousarray(data).tobytes(), media_type="application/octet-stream",
                    headers={"X-Shape": ",".join(map(str, data.shape))})


@lru_cache(maxsize=24)
def _mesh_bytes(seed, method, views):
    import trimesh
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    _, crack = _volume(seed, method, views)
    _, gt = _volume(seed, "gt", views)
    if crack.sum() < 10:
        raise HTTPException(404, "no cracks detected")
    res = crack.shape[0]
    v, f, _, _ = marching_cubes(ndimage.gaussian_filter(crack.astype(np.float32), 0.8), level=0.3)
    xyz = (-1.0 + (2.0 * v + 1.0) / res)[:, ::-1]               # (z,y,x) index -> (x,y,z)
    mesh = trimesh.Trimesh(vertices=xyz, faces=f[:, ::-1], process=False)
    if method == "gt":
        col = np.tile([255, 92, 72, 255], (len(xyz), 1))
        err = np.zeros(len(xyz))
    else:
        err, _ = cKDTree(np.argwhere(gt)).query(v)
        w = np.clip(err / 3.0, 0, 1)[:, None]
        rgb = (1 - w) * np.array([40, 240, 200]) + w * np.array([255, 170, 40])
        col = np.concatenate([rgb, np.full((len(rgb), 1), 255)], 1)
    mesh.visual.vertex_colors = col.astype(np.uint8)
    buf = io.BytesIO()
    mesh.export(buf, file_type="glb")
    return buf.getvalue(), float(np.median(err)), int(len(f))


@app.get("/api/mesh3d")
def mesh3d(seed: int, method: str = "physistruct", views: int = 8):
    data, med, nf = _mesh_bytes(seed, method, views)
    return Response(content=data, media_type="model/gltf-binary",
                    headers={"X-Median-Error": f"{med:.3f}", "X-Faces": str(nf),
                             "Access-Control-Expose-Headers": "X-Median-Error, X-Faces"})


# ------------------------------------------------------------------ live scan
# "unfamiliar" is the E8 material set (configs/ood_2d.yaml): matrix 0.6, inclusions 1.0,
# 8% texture. The U-Net never saw it; PhysiStruct is told the phases, as in E8.
OOD_MATERIAL = load_config("configs/ood_2d.yaml")["sets"]["material"]
MATERIALS = {"standard": {}, "unfamiliar": OOD_MATERIAL["phantom"]}


@lru_cache(maxsize=8)
def _phantom(kind, seed, material="standard"):
    cfg = copy.deepcopy(CFG2)
    cfg["phantom"].update(MATERIALS[material])
    if kind == "blank":
        cfg["phantom"]["n_cracks"] = [0, 0]
    return generate_phantom_2d(seed, cfg)


@app.get("/api/specimen_image")
def specimen_image(kind: str = "blank", seed: int = 7, material: str = "standard"):
    if material not in MATERIALS:
        raise HTTPException(400, "unknown material")
    ph = _phantom(kind, seed, material)
    return {"kind": kind, "seed": seed, "material": material, "mu": _b64(_mu_u8(ph["mu"])),
            "size": int(ph["mu"].shape[0]), "cracks": [c["width_px"] for c in ph["meta"]["cracks"]]}


SCAN_LOCK = asyncio.Lock()


def _specimen_with_strokes(kind, seed, strokes, material="standard"):
    ph = _phantom(kind, seed, material)
    res, f = RES2, HR2 // RES2
    region = ndimage.binary_erosion(ph["object"], iterations=4)
    strokes = strokes.astype(bool) & region & (ph["mu"] > 0.3) & ~ndimage.binary_dilation(ph["crack"], iterations=1)
    mu_hr = ph["mu_hr"].astype(np.float32).copy()
    mu_hr[np.kron(strokes, np.ones((f, f), dtype=bool))] = 0.0
    mu_lr = mu_hr.reshape(res, f, res, f).mean(axis=(1, 3))
    sample = {"mu": mu_lr, "object": ph["object"], "crack": ph["crack"] | strokes, "ignore": ph["ignore"],
              "mu_matrix": float(MATERIALS[material].get("mu_matrix", CFG2["phantom"]["mu_matrix"]))}
    return mu_hr, sample


RES2, HR2 = CFG2["data"]["recon_res"], CFG2["data"]["hi_res"]


def _chi2(mu, sample, p, ang, I0):
    """Physics check (scripts/consistency.py): re-project the image, masked to the specimen,
    and compare with the measurement. ~1 = explains the scan to the noise level, >> 1 = contradicts it.
    Needs no ground truth. Undefined for noise-free data."""
    if I0 is None:
        return None
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(mu, np.float32) * sample["object"]).to(p.device)
        r = forward_project(x, ang, p.shape[1], 2 * x.shape[0]) - p
        return round(float((r ** 2 * I0 * torch.exp(-p)).mean()), 3)


def crack_thr(method, V, detector, global_thr):
    """Crack threshold of a method: the val-tuned one of the chosen detector."""
    if detector == "texture" and LOCAL_THR.get(method):
        return float(_nearest(LOCAL_THR[method], V))
    return global_thr


def _pack(mu, sample, thr, method, t0, it=None, total=None, chi2=None, detector="global", report=False):
    sigma = LOCAL_SIGMA if detector == "texture" else None
    m, pred = evaluate(mu, sample, CFG2["eval"], mu_matrix=sample["mu_matrix"], threshold=thr, fast=True,
                       local_sigma=sigma)
    msg = {"type": "recon", "method": method, "mu": _b64(_mu_u8(mu)), "crack": _b64(pred.astype(np.uint8)),
           "size": int(mu.shape[0]), "dice": round(m["dice_tol"], 4), "psnr": round(m["psnr"], 2),
           "time": round(time.time() - t0, 2), "chi2": chi2}
    if it is not None:
        msg.update({"iter": it, "total": total})
    if report:
        msg["report"] = crack_report(pred, FOV_MM)
    return msg


LABELS = {"fbp": "FBP", "sart_tv": "SART+TV", "unet": "U-Net", "physistruct": "PhysiStruct"}


def _save_scan(rec):
    """Store a finished scan (all images, scores and reports) + its inspection report image."""
    SCANS.mkdir(parents=True, exist_ok=True)
    (SCANS / f"{rec['id']}.json").write_text(json.dumps(rec), encoding="utf-8")
    render_inspection_png(rec, SCANS / f"{rec['id']}.png")


@app.get("/api/scans")
def list_scans(limit: int = 30):
    out = []
    for f in sorted(SCANS.glob("*.json"), reverse=True)[:limit] if SCANS.exists() else []:
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({k: r.get(k) for k in ("id", "time", "kind", "seed", "views", "dose", "material", "detector")}
                   | {"scores": {x["method"]: x["dice"] for x in r.get("results", [])},
                      "n_cracks": (r.get("gt", {}).get("report") or {}).get("n_cracks")})
    return out


def _scan_file(scan_id, ext):
    if not scan_id.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(400, "bad id")
    f = SCANS / f"{scan_id}.{ext}"
    if not f.exists():
        raise HTTPException(404, "no such scan")
    return f


@app.get("/api/scans/{scan_id}")
def get_scan(scan_id: str):
    return JSONResponse(json.loads(_scan_file(scan_id, "json").read_text(encoding="utf-8")))


@app.get("/api/scans/{scan_id}/report.png")
def scan_report(scan_id: str):
    return FileResponse(_scan_file(scan_id, "png"), media_type="image/png")


@app.websocket("/ws/scan")
async def ws_scan(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            req = await ws.receive_json()
            if SCAN_LOCK.locked():
                await ws.send_json({"type": "busy"})
                continue
            async with SCAN_LOCK:
                await _run_scan(ws, req)
    except WebSocketDisconnect:
        return


async def _run_scan(ws, req):
    loop = asyncio.get_running_loop()
    V = int(req.get("views", 16))
    I0 = None if req.get("I0") in (None, "inf") else float(req["I0"])
    kind, seed = req.get("kind", "blank"), int(req.get("seed", 7))
    material = req.get("material", "standard")
    detector = "texture" if req.get("detector") == "texture" else "global"
    if material not in MATERIALS:
        await ws.send_json({"type": "error", "message": "unknown material"})
        return
    strokes = np.frombuffer(base64.b64decode(req["strokes"]), dtype=np.uint8).reshape(RES2, RES2) \
        if req.get("strokes") else np.zeros((RES2, RES2), np.uint8)
    t0 = time.time()
    mu_hr, sample = await loop.run_in_executor(None, _specimen_with_strokes, kind, seed, strokes, material)
    gt_region = eval_region(sample["object"], CFG2["eval"]["edge_erode_px"])
    gt_msg = {"type": "gt", "mu": _b64(_mu_u8(sample["mu"])), "size": RES2,
              "crack": _b64(sample["crack"].astype(np.uint8)), "n_crack_px": int(sample["crack"].sum()),
              "report": crack_report(sample["crack"] & gt_region & ~sample["ignore"], FOV_MM)}
    await ws.send_json(gt_msg)
    now = datetime.datetime.now()
    record = {"id": now.strftime("%Y%m%d-%H%M%S"), "time": now.strftime("%Y-%m-%d %H:%M"), "kind": kind,
              "seed": seed, "views": V, "dose": req.get("I0", "1e4"), "material": material, "detector": detector,
              "strokes": req.get("strokes"), "gt": {k: v for k, v in gt_msg.items() if k != "type"}, "results": []}

    def keep(msg):
        record["results"].append({"label": LABELS[msg["method"]], **{k: v for k, v in msg.items() if k != "type"}})

    def simulate():
        ang = make_angles(V, DEVICE)
        with torch.no_grad():
            p = forward_project(torch.from_numpy(mu_hr).to(DEVICE), ang, CFG2["ct"]["n_det"],
                                CFG2["ct"]["sim_samples"], sub_rays=CFG2["ct"]["sim_sub_rays"])
        p, _ = add_poisson_noise(p, I0, seed=V * 7919 + seed)
        return p, ang
    p, ang = await loop.run_in_executor(None, simulate)
    sino = p.cpu().numpy()
    await ws.send_json({"type": "sinogram", "views": V, "det": int(sino.shape[1]),
                        "angles": [round(float(a), 5) for a in ang.cpu().numpy()],
                        "data": _b64((np.clip(sino / max(sino.max(), 1e-6), 0, 1) * 255).astype(np.uint8))})

    for m in ("fbp", "sart_tv"):
        params, thr = baseline_setting(m, V)
        thr = crack_thr(m, V, detector, thr)

        def run(m=m, params=params):
            with torch.enable_grad():
                r = fbp(p, ang, RES2, **params) if m == "fbp" else \
                    sirt_tv(p, ang, RES2, n_subsets=V, support_radius=0.9, **params)
            r = r.detach().cpu().numpy()
            return r, _chi2(r, sample, p, ang, I0)
        t1 = time.time()
        rec, c2 = await loop.run_in_executor(None, run)
        msg = await loop.run_in_executor(None, lambda: _pack(rec, sample, thr, m, t1, chi2=c2, detector=detector, report=True))
        keep(msg)
        await ws.send_json(msg)

    # supervised U-Net (trained on 2,000 synthetic specimens): instant, but never saw this crack
    if (RES / "unet/unet_mixed.pt").exists() and UNET_THR.get("unet_mixed"):
        from physistruct.unet import unet_predict
        t1 = time.time()
        mu_t, prob_t = await loop.run_in_executor(None, lambda: unet_predict(p, ang, RES2, "unet_mixed"))
        thr_u = float(_nearest(UNET_THR["unet_mixed"], V))
        mu_u, prob = mu_t.cpu().numpy(), prob_t.cpu().numpy()
        m, pred = evaluate_mask(mu_u, prob, sample, CFG2["eval"], thr_u, fast=True)
        c2 = await loop.run_in_executor(None, _chi2, mu_u, sample, p, ang, I0)
        msg = {"type": "recon", "method": "unet", "mu": _b64(_mu_u8(mu_u)),
               "crack": _b64(pred.astype(np.uint8)), "size": RES2, "dice": round(m["dice_tol"], 4),
               "psnr": round(m["psnr"], 2), "time": round(time.time() - t1, 2), "chi2": c2,
               "report": crack_report(pred, FOV_MM)}
        keep(msg)
        await ws.send_json(msg)

    # PhysiStruct: train in a worker thread, stream snapshots through an asyncio queue
    cfg = copy.deepcopy(PHYS2)
    cfg["train"]["log_every"] = 100
    if material == "unfamiliar":
        cfg["loss"]["phases"] = OOD_MATERIAL["phases"]
    total, thr = cfg["train"]["iters"], crack_thr("physistruct", V, detector, phys_threshold(V))
    q: asyncio.Queue = asyncio.Queue()
    counter = {"it": 0}
    t1 = time.time()

    def monitor(model):
        counter["it"] += cfg["train"]["log_every"]
        mu = model.render(RES2, supersample=1).cpu().numpy()
        loop.call_soon_threadsafe(q.put_nowait, ("snap", (mu, _chi2(mu, sample, p, ang, I0)), min(counter["it"], total)))
        return {}

    def work():
        try:
            model, _ = fit_inr(p, ang, cfg, I0=I0, device=DEVICE, monitor=monitor)
            mu = model.render(RES2, supersample=2).cpu().numpy()
            loop.call_soon_threadsafe(q.put_nowait, ("done", (mu, _chi2(mu, sample, p, ang, I0)), total))
        except Exception as e:                                    # surface errors to the UI
            loop.call_soon_threadsafe(q.put_nowait, ("error", str(e), 0))

    threading.Thread(target=work, daemon=True).start()
    while True:
        kind_, payload, it = await q.get()
        if kind_ == "error":
            await ws.send_json({"type": "error", "message": payload})
            return
        final = kind_ == "done"
        msg = await loop.run_in_executor(None, lambda: _pack(payload[0], sample, thr, "physistruct", t1, it, total,
                                                             chi2=payload[1], detector=detector, report=final))
        await ws.send_json(msg)
        if final:
            keep(msg)
            break
    record["total_time"] = round(time.time() - t0, 1)
    try:
        await loop.run_in_executor(None, _save_scan, record)
        saved = record["id"]
    except Exception as e:                                        # saving must never break the demo
        print("could not save scan:", e)
        saved = None
    await ws.send_json({"type": "done", "time": record["total_time"], "scan_id": saved})


if __name__ == "__main__":
    import socket
    import sys

    import uvicorn
    with socket.socket() as s:                                   # friendly message instead of WinError 10048
        if s.connect_ex(("127.0.0.1", 8000)) == 0:
            print("Port 8000 is already in use: the demo is probably already running.\n"
                  "  -> just open http://127.0.0.1:8000 in the browser, or\n"
                  "  -> close the other server window (Ctrl+C there) and run this again.")
            sys.exit(1)
    print("PhysiStruct AI  ->  http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
