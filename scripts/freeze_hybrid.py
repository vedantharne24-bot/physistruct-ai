"""Freeze the val-tuned hybrid anchor weight and threshold into configs/hybrid_2d.yaml
and results/tune/hybrid_best.yaml (used by run_experiments / run_ood)."""

import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.utils import PROJECT_ROOT  # noqa: E402

best = yaml.safe_load((PROJECT_ROOT / "results/tune/hybrid16_best.yaml").read_text())
w = float(best["overrides"]["hybrid.w_anchor"])
thr = float(best["threshold"])
cfg_path = PROJECT_ROOT / "configs/hybrid_2d.yaml"
s = cfg_path.read_text(encoding="utf-8")
s = re.sub(r"(  w_anchor: )\S+(\s+#.*)?", lambda m: f"{m.group(1)}{w:g}          # tuned on val (results/tune/hybrid16.csv)", s)
s = re.sub(r"(  threshold: )\S+", lambda m: f"{m.group(1)}{thr}", s)
cfg_path.write_text(s, encoding="utf-8")
(PROJECT_ROOT / "results/tune/hybrid_best.yaml").write_text(
    yaml.safe_dump({"overrides": {}, "threshold": thr, "val_dice_tol": float(best["val_dice_tol"]),
                    "source": f"hybrid16 grid, w_anchor={w:g}"}), encoding="utf-8")
print(f"hybrid frozen: w_anchor={w:g}, threshold={thr}, val Dice_tol={best['val_dice_tol']:.4f}")
