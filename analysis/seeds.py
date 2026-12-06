"""Повтор обучения с разными seed: насколько стабильны метрики на validation."""

import json
from pathlib import Path
import numpy as np
from project.common import ROOT
from project import pipeline

SEEDS = [17, 1, 2, 3, 4]
KEYS = ["end_to_end_accuracy", "brier", "macro_f1"]


def main():
    base = ROOT / "outputs/analysis/seeds"
    table = {}
    for seed in SEEDS:
        models = base / f"seed_{seed}/models"
        pipeline.train(ROOT, models, seed=seed)
        for kind in ["last", "mean", "gru"]:
            pred = pipeline.predict(ROOT, models, base / f"seed_{seed}/{kind}", kind=kind)
            agg = pipeline.outcome_metrics(ROOT, pred)["aggregate"]
            best = json.loads((models / f"{kind}.history.json").read_text())["best_epoch"]
            table.setdefault(kind, []).append(dict(seed=seed, best_epoch=best, **{k: agg[k] for k in KEYS}))
    summary = {}
    for kind, rows in table.items():
        summary[kind] = {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in KEYS}
        print(kind, {k: f"{m:.3f} ± {s:.3f}" for k, (m, s) in summary[kind].items()},
              "best_epoch", [r["best_epoch"] for r in rows])
    Path(base / "seeds.json").write_text(json.dumps(dict(runs=table, summary=summary), indent=2))


if __name__ == "__main__":
    main()
