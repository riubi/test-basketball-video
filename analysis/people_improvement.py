"""Моё улучшение DeepSORT: не выдавать старый прогноз рамки потерянного трека.

Выбор k только на development, потом то же k на evaluation (обычный и с пропусками).
"""

import json
import motmetrics as mm
from project.common import ROOT, stress_input
from players.people_io import load_manifest, load_clip, load_labels
from players.people_metrics import accumulator
from players import people_student as ps

FIELDS = ["idf1", "mota", "num_switches", "num_false_positives", "num_misses", "recall"]


def score(clips, k, gaps=False):
    accs = []
    for clip in clips:
        data = load_clip(ROOT / "players", clip)
        if gaps:
            data = stress_input(data)
        rows = ps.track_with_deepsort(data, clip["fps"], max_predicted_steps=k)
        rows = [r | dict(tracks=[t for t in r["tracks"] if t["bbox"] is not None]) for r in rows]
        accs.append(accumulator(rows, load_labels(ROOT / "players", clip)))
    res = mm.metrics.create().compute_many(accs, names=[str(i) for i in range(len(accs))],
                                           metrics=FIELDS, generate_overall=True)
    return res.loc["OVERALL"].to_dict()


def main():
    clips = load_manifest(ROOT / "players")["clips"]
    dev = [c for c in clips if c["split"] == "development"]
    ev = [c for c in clips if c["split"] == "evaluation"]
    result = dict(development={}, evaluation={}, evaluation_gaps={})
    print("development")
    for k in [None, 5, 3, 2, 1, 0]:
        r = score(dev, k)
        result["development"][str(k)] = r
        print(f"  k={k}", {a: round(b, 3) for a, b in r.items()})
    best = max([k for k in result["development"] if k != "None"],
               key=lambda k: result["development"][k]["mota"])
    result["chosen_k"] = int(best)
    print("chosen k =", best)
    for name, gaps in [("evaluation", False), ("evaluation_gaps", True)]:
        print(name)
        for k in [None, int(best)]:
            r = score(ev, k, gaps)
            result[name][str(k)] = r
            print(f"  k={k}", {a: round(b, 3) for a, b in r.items()})
    (ROOT / "outputs/analysis").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/analysis/people_improvement.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
