"""Ошибка прогноза мяча на 0,2 с и сколько детекций отброшено стробом."""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from project.common import ROOT, checked_detections
from shots.outcome_io import load_recordings
from shots import outcome_student as s

OUT = ROOT / "outputs/analysis"


def raw_ball(objects):
    balls = [o for o in objects if o["class_name"] == "ball" and o["confidence"] >= s.BALL_INIT_CONF]
    if not balls:
        return None
    b = max(balls, key=lambda o: o["confidence"])["box"]
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = {}
    for row in load_recordings(ROOT):
        rim = np.asarray(row["rim_bbox"], float)
        w = rim[2] - rim[0]
        det = checked_detections(ROOT, row)
        tr = s.track_ball(det, rim)
        times = np.array([t for _, t, _ in det])
        kf, still, fast = [], [], []
        for i, r in enumerate(tr):
            if r["x"] is None or not r["observed"]:
                continue
            j = int(np.argmin(np.abs(times - (r["time_s"] + s.FORECAST_S))))
            if abs(times[j] - r["time_s"] - s.FORECAST_S) > 0.02 or not tr[j]["observed"]:
                continue
            truth = np.array([tr[j]["x"], tr[j]["y"]])
            e_kf = np.linalg.norm(np.array([r["pred_x"], r["pred_y"]]) - truth) / w
            e_still = np.linalg.norm(np.array([r["x"], r["y"]]) - truth) / w
            kf.append(e_kf)
            still.append(e_still)
            fast.append(np.hypot(r["vx"], r["vy"]) / w > 3)
        kf, still, fast = map(np.array, (kf, still, fast))
        observed = sum(r["observed"] for r in tr)
        with_ball = sum(raw_ball(o) is not None for _, _, o in det)
        rejected = sum(
            r["x"] is not None and not r["observed"]
            and any(o["class_name"] == "ball" and o["confidence"] >= s.BALL_MIN_CONF for o in objs)
            for r, (_, _, objs) in zip(tr, det)
        )
        table[row["sample_id"]] = dict(
            split=row["split"],
            pairs=len(kf),
            kf_median_w=float(np.median(kf)),
            still_median_w=float(np.median(still)),
            kf_fast_median_w=float(np.median(kf[fast])),
            still_fast_median_w=float(np.median(still[fast])),
            rim_width_px=float(w),
            steps=len(tr),
            observed=int(observed),
            predicted=int(sum(r["x"] is not None and not r["observed"] for r in tr)),
            no_state=int(sum(r["x"] is None for r in tr)),
            confident_ball_steps=int(with_ball),
            rejected_steps=int(rejected),
        )
    Path(OUT / "ball_forecast.json").write_text(json.dumps(table, indent=2))
    for k, v in table.items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})

    row = [r for r in load_recordings(ROOT) if r["sample_id"] == "indoor_09"][0]
    rim = np.asarray(row["rim_bbox"], float)
    det = checked_detections(ROOT, row)
    tr = s.track_ball(det, rim)
    sel = [i for i, r in enumerate(tr) if 92.2 <= r["time_s"] <= 94.4]
    fig, ax = plt.subplots(figsize=(7, 5))
    raw = [raw_ball(det[i][2]) for i in sel]
    raw = np.array([p for p in raw if p is not None])
    ax.scatter(raw[:, 0], raw[:, 1], s=14, c="gray", label="детекция (conf>=0.3)")
    xs = [(tr[i]["x"], tr[i]["y"]) for i in sel if tr[i]["x"] is not None]
    ax.plot(*np.array(xs).T, "-", c="tab:blue", lw=1, label="Калман")
    for i in sel:
        r = tr[i]
        if r["x"] is not None and not r["observed"]:
            ax.plot(r["x"], r["y"], "o", mfc="none", c="tab:blue", ms=6)
    for i in sel[::3]:
        r = tr[i]
        if r["x"] is not None and r["observed"]:
            ax.annotate("", (r["pred_x"], r["pred_y"]), (r["x"], r["y"]),
                        arrowprops=dict(arrowstyle="->", color="tab:red"))
    ax.plot([], [], "o", mfc="none", c="tab:blue", label="шаг без наблюдения")
    ax.plot([], [], c="tab:red", label="прогноз на 0,2 с")
    ax.add_patch(plt.Rectangle(rim[:2], rim[2] - rim[0], rim[3] - rim[1], fill=False, ec="orange", lw=2))
    ax.axhline(rim[1] - 0.5 * (rim[2] - rim[0]), ls="--", c="orange", lw=1, label="линия подлёта")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title("indoor_09, попытка 11 (93.5 с), пиксели кадра")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "report_assets/ball_forecast.png", dpi=110)


if __name__ == "__main__":
    main()
