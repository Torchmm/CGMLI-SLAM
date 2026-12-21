"""Compare parking01 LVIO trajectories on a common 10 Hz grid after early yaw alignment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


START_NS = 1745898384500778437  # First image of the parking01 conversion.


def read_positions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows)
        values = np.asarray([[(int(row[0]) - START_NS) * 1e-9, *map(float, row[1:4])] for row in rows])
    if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError(f"Need one continuous, finite trajectory in {path}")
    return values


def xyz(data, times):
    if times[0] < data[0, 0] or times[-1] > data[-1, 0]:
        raise ValueError("Trajectory does not cover the requested grid and alignment interval")
    return np.column_stack([np.interp(times, data[:, 0], data[:, i]) for i in range(1, 4)])


def rms(vectors):
    return round(float(np.sqrt(np.mean(np.sum(vectors**2, axis=1)))), 6)


def distance_drift(truth, delta):
    """RMS change in aligned position error over fixed ground-truth path lengths.

    Start every 10 m to avoid overweighting slow sections. Repeated distances
    use the first arrival. No yaw/translation fit is performed per segment.
    """
    path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(truth, axis=0), axis=1))]
    distances, first = np.unique(path, return_index=True)
    result = {}
    for length in (50, 100, 200):
        if distances[-1] < length:
            continue
        starts = np.arange(0., distances[-1] - length + 1e-8, 10.)
        def displacement(values):
            return np.column_stack([np.interp(starts + length, distances, component)
                                    - np.interp(starts, distances, component)
                                    for component in values[first].T])

        differences = displacement(delta)
        chord = displacement(truth)
        span = np.linalg.norm(chord, axis=1)
        # Direction is defined by independent ground truth. Do not project a
        # U-turn or a curved run onto an arbitrary "pipe axis".
        keep = span >= .995 * length
        straight = {"count": int(keep.sum())}
        if keep.any():
            axis = chord[keep] / span[keep, None]
            along = (differences[keep] * axis).sum(axis=1, keepdims=True)
            straight.update(along_rms_m=rms(along), along_bias_m=round(float(along.mean()), 6),
                            transverse_rms_m=rms(differences[keep] - along * axis))
        result[str(length)] = {"count": len(starts), "rms_m": rms(differences), "straight": straight}
    return result


def compare(estimate, truth, end):
    fit = np.arange(35., 51., 3.)
    x, y = xyz(estimate, fit), xyz(truth, fit)
    u = x[:, :2] - x[:, :2].mean(axis=0)
    v = y[:, :2] - y[:, :2].mean(axis=0)
    angle = np.arctan2(np.sum(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]), np.sum(u*v))
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    offset = (y - x @ rotation.T).mean(axis=0)
    times = np.arange(500, end*10 - 1) * .1
    reference = xyz(truth, times)
    delta = xyz(estimate, times) @ rotation.T + offset - reference
    results = {}
    boundaries = [50] + [k for k in (300, 390, 420, 450) if k < end] + [end]
    for lo, hi in dict.fromkeys([(50, end), *zip(boundaries, boundaries[1:])]):
        segment = delta[(times >= lo) & (times < hi)]
        if len(segment) > 10:
            results[f"{lo}-{hi}"] = {
                "position_rms_m": rms(segment),
                "displacement_1s_rms_m": rms(segment[10:] - segment[:-10]),
            }
    return {"max_gap_s": float(np.max(np.diff(estimate[:, 0]))), "intervals_s": results,
            "distance_drift_m": distance_drift(reference, delta)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groundtruth", type=Path)
    parser.add_argument("trajectories", type=Path, nargs="+")
    parser.add_argument("--end", type=int, choices=(100, 580), required=True)
    args = parser.parse_args()
    truth = read_positions(args.groundtruth)
    print(json.dumps({str(p): compare(read_positions(p), truth, args.end) for p in args.trajectories}, indent=2))
