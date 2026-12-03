"""PhysiStruct AI - interactive demo (Gradio).

Tabs
  1. Draw, scan, reconstruct   draw cracks, simulate a sparse X-ray scan, and watch
                               FBP, SART+TV and PhysiStruct reconstruct it live
  2. Compare methods           precomputed test-set reconstructions for every method
  3. 3D crack viewer           crack surfaces from the 3D experiments (.glb meshes)
  4. Results                   figures and tables from the experiments

Run:  python app.py    (then open http://127.0.0.1:7860)
Everything runs locally and offline.
"""

import copy
import queue
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
import yaml
from scipy import ndimage

from physistruct.baselines import fbp, sirt_tv
from physistruct.ct import add_poisson_noise, forward_project, make_angles
from physistruct.metrics import evaluate
from physistruct.phantoms import generate_phantom_2d
from physistruct.train import fit_inr
from physistruct.utils import PROJECT_ROOT, get_device, load_config

DEVICE = get_device()
DATA_CFG = load_config("configs/default_2d.yaml")
PHYS_CFG = load_config("configs/physistruct_2d.yaml")
RES, HR = DATA_CFG["data"]["recon_res"], DATA_CFG["data"]["hi_res"]
DISPLAY = 384
METHODS = [("fbp", "FBP"), ("sart", "SART"), ("sart_tv", "SART+TV"),
           ("plain_inr", "Plain INR"), ("physistruct", "PhysiStruct")]


def _yaml(path, default=None):
    p = PROJECT_ROOT / path
    if not p.exists():
        return default
    with open(p) as f:
        return yaml.safe_load(f)


BASELINES_TUNED = _yaml("configs/baselines_tuned.yaml", {})
PHYS_THR = (_yaml("results/tune/physistruct_best.yaml") or {}).get(
    "threshold", PHYS_CFG.get("eval", {}).get("threshold", 0.5))


def baseline_setting(method, V):
    table = BASELINES_TUNED.get(method)
    if not table:
        return {"window": "hann"} if method == "fbp" else {"n_iter": 3, "relax": 1.0, "tv_weight": 0.02}, 0.5
    k = min(table, key=lambda x: abs(int(x) - V))
    return table[k]["params"], table[k]["threshold"]


# ------------------------------------------------------------------ rendering
def to_rgb(mu, crack=None, vmax=1.5):
    """Grayscale attenuation image, optionally with detected cracks in red."""
    g = np.clip(mu / vmax, 0, 1)
    rgb = np.stack([g, g, g], -1)
    if crack is not None:
        rgb[crack] = 0.35 * rgb[crack] + 0.65 * np.array([0.89, 0.29, 0.29])
    rgb = (rgb * 255).astype(np.uint8)
    k = DISPLAY // rgb.shape[0]
    return np.kron(rgb, np.ones((k, k, 1), dtype=np.uint8)) if k > 1 else rgb


def sinogram_rgb(p):
    s = p.T / max(p.max(), 1e-6)
    img = (np.clip(s, 0, 1) * 255).astype(np.uint8)
    img = np.repeat(img, max(1, DISPLAY // img.shape[1]), axis=1)
    return np.stack([img] * 3, -1)


# ------------------------------------------------------------- tab 1: drawing
def base_specimen(seed=7):
    cfg = copy.deepcopy(DATA_CFG)
    cfg["phantom"]["n_cracks"] = [0, 0]
    return generate_phantom_2d(seed, cfg)


BASE = base_specimen()


def editor_value(ph):
    g = (np.clip(ph["mu"] / 1.5, 0, 1) * 255).astype(np.uint8)
    rgba = np.kron(np.stack([g, g, g, np.full_like(g, 255)], -1), np.ones((2, 2, 1), dtype=np.uint8))
    return {"background": rgba, "layers": [], "composite": rgba}          # 512 x 512 canvas


def random_crack_editor():
    ph = generate_phantom_2d(int(np.random.randint(10_000, 99_999)), DATA_CFG)
    return editor_value(ph), ph


def blank_editor():
    return editor_value(BASE), BASE


def drawn_specimen(editor, ph):
    """Specimen = current phantom + dark strokes drawn over the matrix (new cracks)."""
    comp = editor.get("composite") if isinstance(editor, dict) else editor
    if comp is None:
        raise gr.Error("Draw a crack first (or press Random crack).")
    comp = np.asarray(comp)
    gray = comp[..., :3].mean(-1) / 255.0
    gray = gray.reshape(RES, gray.shape[0] // RES, RES, gray.shape[1] // RES).mean(axis=(1, 3))
    region = ndimage.binary_erosion(ph["object"], iterations=4)
    strokes = region & (gray < 0.25) & (ph["mu"] > 0.3) & ~ndimage.binary_dilation(ph["crack"], iterations=1)
    f = HR // RES
    mu_hr = ph["mu_hr"].astype(np.float32).copy()
    mu_hr[np.kron(strokes, np.ones((f, f), dtype=bool))] = 0.0
    mu_lr = mu_hr.reshape(RES, f, RES, f).mean(axis=(1, 3))
    sample = {"mu": mu_lr, "object": ph["object"], "crack": ph["crack"] | strokes,
              "ignore": ph["ignore"]}
    return mu_hr, sample


def scan_and_reconstruct(editor, ph, views, noisy, progress=gr.Progress()):
    mu_hr, sample = drawn_specimen(editor, ph)
    if sample["crack"].sum() < 5:
        raise gr.Error("No crack found. Draw a dark line inside the specimen.")
    V = int(views)
    I0 = 1e4 if noisy else None
    ang = make_angles(V, DEVICE)
    with torch.no_grad():
        p = forward_project(torch.from_numpy(mu_hr).to(DEVICE), ang, DATA_CFG["ct"]["n_det"],
                            DATA_CFG["ct"]["sim_samples"], sub_rays=DATA_CFG["ct"]["sim_sub_rays"])
    p, _ = add_poisson_noise(p, I0, seed=V)
    sino = sinogram_rgb(p.cpu().numpy())

    outs = {}
    for m in ("fbp", "sart_tv"):
        params, thr = baseline_setting(m, V)
        with torch.enable_grad():
            rec = (fbp(p, ang, RES, **params) if m == "fbp" else
                   sirt_tv(p, ang, RES, n_subsets=V, support_radius=0.9, **params))
        rec = rec.detach().cpu().numpy()
        met, pred = evaluate(rec, sample, DATA_CFG["eval"], threshold=thr, fast=True)
        outs[m] = (to_rgb(rec, pred), f"{met['dice_tol']:.2f}")
    blank = to_rgb(np.zeros((RES, RES)))
    yield (sino, outs["fbp"][0], outs["sart_tv"][0], blank,
           f"FBP {outs['fbp'][1]}  ·  SART+TV {outs['sart_tv'][1]}  ·  PhysiStruct: training…")

    # PhysiStruct, streamed: training runs in a thread, snapshots come through a queue
    cfg = copy.deepcopy(PHYS_CFG)
    cfg["train"]["log_every"] = 100
    q = queue.Queue()

    def monitor(model):
        q.put(("snap", model.render(RES, supersample=1).cpu().numpy()))
        return {}

    def work():
        model, _ = fit_inr(p, ang, cfg, I0=I0, device=DEVICE, monitor=monitor)
        q.put(("done", model.render(RES, supersample=2).cpu().numpy()))

    threading.Thread(target=work, daemon=True).start()
    it, total = 0, cfg["train"]["iters"]
    while True:
        kind, mu = q.get()
        it = min(it + 100, total)
        progress(it / total, desc=f"PhysiStruct iteration {it}/{total}")
        met, pred = evaluate(mu, sample, DATA_CFG["eval"], threshold=PHYS_THR, fast=True)
        status = (f"FBP {outs['fbp'][1]}  ·  SART+TV {outs['sart_tv'][1]}  ·  "
                  f"PhysiStruct {met['dice_tol']:.2f}" + ("" if kind == "done" else f"  (iteration {it})"))
        yield sino, outs["fbp"][0], outs["sart_tv"][0], to_rgb(mu, pred), status
        if kind == "done":
            break


# --------------------------------------------------------- tab 2: comparison
def load_results():
    p = PROJECT_ROOT / "results/experiments_test.csv"
    return pd.read_csv(p, dtype={"I0": str}) if p.exists() else pd.DataFrame()


def compare(seed, views):
    seed, V = int(seed), int(views)
    from physistruct.data import load_sample
    try:
        smp = load_sample(DATA_CFG, "test", seed)
    except FileNotFoundError:
        raise gr.Error("Test data not found. Run scripts/make_dataset.py first.")
    df = load_results()
    images = [(to_rgb(smp["mu"], smp["crack"]), "Ground truth (cracks in red)")]
    for m, label in METHODS:
        path = PROJECT_ROOT / f"results/recons/test/{m}/{seed}_v{V}_I1e4.npy"
        if not path.exists():
            continue
        mu = np.load(path).astype(np.float32)
        row = df[(df.method == m) & (df.views == V) & (df.seed == seed) & (df.I0 == "1e4")]
        thr = float(row.threshold.iloc[0]) if len(row) else 0.5
        _, pred = evaluate(mu, smp, DATA_CFG["eval"], threshold=thr, fast=True)
        cap = f"{label}: Dice {row.dice_tol.iloc[0]:.2f}, PSNR {row.psnr.iloc[0]:.1f} dB" if len(row) else label
        images.append((to_rgb(mu, pred), cap))
    if len(images) == 1:
        raise gr.Error("No reconstructions yet. Run scripts/run_experiments.py --exp E1_views.")
    return images


# ----------------------------------------------------------------- tab 3: 3D
def mesh_choices():
    d = PROJECT_ROOT / "results/meshes"
    return sorted({p.stem.rsplit("_", 1)[0] for p in d.glob("*_gt.glb")}) if d.exists() else []


def show_meshes(name):
    d = PROJECT_ROOT / "results/meshes"
    gt, pred = d / f"{name}_gt.glb", d / f"{name}_physistruct.glb"
    return (str(gt) if gt.exists() else None), (str(pred) if pred.exists() else None)


# ----------------------------------------------------------------- the app
def build():
    with gr.Blocks(title="PhysiStruct AI") as demo:
        gr.Markdown("# PhysiStruct AI\nPhysics-informed neural fields that find hidden micro-cracks "
                    "from a handful of X-rays.")
        with gr.Tab("1 · Draw, scan, reconstruct"):
            with gr.Row():
                with gr.Column(scale=1):
                    specimen = gr.State(BASE)
                    editor = gr.ImageEditor(
                        value=editor_value(BASE),
                        type="numpy", image_mode="RGBA", label="Specimen: draw cracks in black",
                        brush=gr.Brush(colors=["#000000"], default_size=3, color_mode="fixed"),
                        eraser=gr.Eraser(default_size=8), canvas_size=(512, 512), height=420)
                    with gr.Row():
                        views = gr.Slider(8, 64, value=16, step=1, label="Number of X-ray views")
                        noisy = gr.Checkbox(value=True, label="Photon noise (I₀ = 10⁴)")
                    with gr.Row():
                        clr = gr.Button("Clear")
                        rnd = gr.Button("Random crack")
                        go = gr.Button("Scan and reconstruct", variant="primary")
                with gr.Column(scale=2):
                    status = gr.Markdown("Draw a crack, then press **Scan and reconstruct**.")
                    with gr.Row():
                        sino = gr.Image(label="X-ray measurements (sinogram)", height=260)
                        out_fbp = gr.Image(label="FBP (classical CT)", height=260)
                    with gr.Row():
                        out_sart = gr.Image(label="SART+TV (iterative)", height=260)
                        out_phys = gr.Image(label="PhysiStruct (ours)", height=260)
            rnd.click(random_crack_editor, outputs=[editor, specimen])
            clr.click(blank_editor, outputs=[editor, specimen])
            go.click(scan_and_reconstruct, [editor, specimen, views, noisy],
                     [sino, out_fbp, out_sart, out_phys, status])

        with gr.Tab("2 · Compare methods"):
            with gr.Row():
                seed = gr.Dropdown([str(s) for s in range(2000, 2020)], value="2001", label="Test specimen")
                cv = gr.Radio(["8", "16", "32", "64"], value="16", label="X-ray views")
                cbtn = gr.Button("Show", variant="primary")
            gallery = gr.Gallery(columns=3, height=620, object_fit="contain", label="Reconstructions")
            cbtn.click(compare, [seed, cv], gallery)

        with gr.Tab("3 · 3D crack viewer"):
            names = mesh_choices()
            first = show_meshes(names[0]) if names else (None, None)
            pick = gr.Dropdown(names, value=names[0] if names else None, label="3D test specimen")
            with gr.Row():
                m_gt = gr.Model3D(value=first[0], label="Ground-truth cracks", height=460,
                                  camera_position=(45, 70, None))
                m_pr = gr.Model3D(value=first[1], height=460, camera_position=(45, 70, None),
                                  label="PhysiStruct cracks (colored by error: green close, amber far)")
            pick.change(show_meshes, pick, [m_gt, m_pr])

        with gr.Tab("4 · Results"):
            figs = PROJECT_ROOT / "results/figs/test"
            for name, cap in [("fig_views.png", "Accuracy vs number of views"),
                              ("fig_noise.png", "Robustness to noise"),
                              ("fig_ablation.png", "Ablation: what each physics term contributes"),
                              ("fig_detection.png", "Detection limit by crack width")]:
                if (figs / name).exists():
                    gr.Image(str(figs / name), label=cap, show_label=True)
            for t in sorted((PROJECT_ROOT / "results/tables").glob("*.md")):
                gr.Markdown(t.read_text(encoding="utf-8"))
    return demo


if __name__ == "__main__":
    build().launch()
