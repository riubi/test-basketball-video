"""Кандидаты бросков без модели: TP/FP/FN по всем записям."""

import numpy as np
from project.common import ROOT, checked_detections
from shots.outcome_io import load_recordings, load_features, load_attempts
from shots.stream_utils import predict_stream, evaluate_stream
from shots import outcome_student as s


def main():
    total = dict(train=[0, 0, 0], validation=[0, 0, 0])
    for row in load_recordings(ROOT):
        rim = np.asarray(row["rim_bbox"], float)
        tracks = s.track_ball(checked_detections(ROOT, row), rim)
        cand = s.find_candidates(tracks, rim)
        data = load_features(ROOT, row)
        pred = predict_stream(data["features"], data["time_s"], cand, lambda w: 0.5)
        ev = evaluate_stream(load_attempts(ROOT, row), pred)
        e = ev["event"]
        for i, k in enumerate(["tp", "fp", "fn"]):
            total[row["split"]][i] += e[k]
        miss = [c["attempt_id"] for c in ev["cases"] if c["prediction"] is None]
        obs = np.mean([r["observed"] for r in tracks])
        print(f"{row['sample_id']:11s} {row['split']:10s} tp={e['tp']:2d} fp={e['fp']:2d} fn={e['fn']:2d} "
              f"observed={obs:.2f} missed_attempts={miss}")
    for k, (tp, fp, fn) in total.items():
        print(k, "tp fp fn", tp, fp, fn, "F1", round(2 * tp / (2 * tp + fp + fn), 3))


if __name__ == "__main__":
    main()
