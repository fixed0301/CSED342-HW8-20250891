"""Print a Markdown table of validation PPL and parameters for every run in runs/."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = []
for run in sorted((ROOT / "runs").iterdir()):
    summary_path = run / "summary.json"
    if not summary_path.exists():
        continue
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    val_path = run / "val_metrics.json"
    val_ppl = (json.loads(val_path.read_text(encoding="utf-8"))["perplexity"]
               if val_path.exists() else summary["best_val_perplexity"])
    model = config["model"]
    arch = "/".join(str(model.get(k, "-")) for k in ("norm", "pos_emb", "mlp"))
    rows.append((run.name, arch, model["dropout"], config["train"]["learning_rate"],
                 val_ppl, summary["best_step"], summary["parameters"], summary["train_seconds"]))

print("| Run | norm/pos/mlp | dropout | peak LR | Val PPL | best step | Params | train s |")
print("| :-- | :-- | --: | --: | --: | --: | --: | --: |")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:g} | {r[4]:.4f} | {r[5]} | {r[6]:,} | {r[7]:.0f} |")
