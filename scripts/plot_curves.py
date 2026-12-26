"""Plot validation PPL curves of the runs in runs/ (uses each run's history.json).
Usage: python scripts/plot_curves.py [run names ...]   ->  runs/val_curves.png
"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
names = sys.argv[1:] or sorted(p.name for p in (ROOT / "runs").iterdir()
                               if (p / "history.json").exists())
fig, (full, zoom) = plt.subplots(1, 2, figsize=(11, 4))
for name in names:
    history = json.loads((ROOT / "runs" / name / "history.json").read_text(encoding="utf-8"))
    steps = [r["step"] for r in history]
    ppl = [r["perplexity"] for r in history]
    label = f"{name} (best {min(ppl):.2f})"
    full.plot(steps, ppl, label=label)
    zoom.plot(steps, ppl, label=label)
full.set_yscale("log")
full.set_title("Validation PPL (log scale)")
zoom.set_xlim(1000, max(steps))
zoom.set_ylim(5.5, 17)
zoom.set_title("Validation PPL, steps 1000-5000")
for ax in (full, zoom):
    ax.set_xlabel("training step")
    ax.set_ylabel("validation PPL")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
out = ROOT / "runs" / "val_curves.png"
fig.savefig(out, dpi=150)
print(f"saved {out}")
