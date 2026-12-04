"""Pack qualified nominal causal-teacher flights into the actor's NPZ input format."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def grouped(path, columns):
    cases = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            cases.setdefault(row["case"], []).append([float(row[k]) for k in columns])
    return {k: np.asarray(v) for k, v in cases.items()}


def pack(capture, output):
    plan = json.loads((capture / "plan.json").read_text())
    report = json.loads((capture / "pose_report.json").read_text())
    if any(row.get("split") != "train" or row.get("validation_pulse") for row in plan):
        raise ValueError("This packer accepts nominal flights from the training split")
    observations = [f"obs{i}" for i in range(103)]
    actions = [f"action{i}" for i in range(9)]
    desired = ("fx", "fy", "fz", "mx", "my", "mz")
    teacher = grouped(capture / "precision_teacher.csv", ["t", "phase", *observations, *actions])
    wrench = grouped(capture / "total_wrench.csv", ["t", *desired, *(f"cmd{i}" for i in range(9))])
    actuators = grouped(capture / "samples.csv", ["t", *(f"command{i}" for i in range(5))])
    records = []
    for row in plan:
        name = row["name"]
        if not report[name]["strict"]:
            continue
        values = teacher[name]
        t, phase = values[:, 0], values[:, 1]
        raw = values[:, 2:105].astype(np.float32)
        target = values[:, 105:114].astype(np.float32)
        np.testing.assert_allclose(np.diff(t), .01, atol=2.e-8)
        np.testing.assert_array_equal(t, actuators[name][:, 0])
        np.testing.assert_array_equal(t, wrench[name][:, 0])
        np.testing.assert_allclose(wrench[name][:, 11:16], actuators[name][:, 1:], rtol=2.e-4, atol=2.e-4)
        latch = phase == 0
        np.testing.assert_array_equal(latch, np.rint(100. * t).astype(int) % 2 == 0)
        goal = raw[:, 90:]
        acc = np.diff(goal[:, 7:], axis=0, prepend=goal[:1, 7:]) * 100.
        basis = Rotation.from_quat(goal[:, [4, 5, 6, 3]]).inv()
        raw[:, 74:80] = np.column_stack((basis.apply(acc[:, :3]), basis.apply(acc[:, 3:])))
        motion = (t >= 1.) & (t <= 1. + row["duration"])
        keep = np.sort(np.r_[np.flatnonzero(motion), np.flatnonzero(~motion)[::8]])
        mask = np.ones_like(target, dtype=bool)
        mask[:, :4] = latch[:, None]
        records.append(dict(raw=raw[keep], target=target[keep], mask=mask[keep],
                            case=np.full(len(keep), name), family=np.full(len(keep), row["family"]),
                            time=(t[keep] - 1.).astype(np.float32), wrench=wrench[name][keep, 1:7].astype(np.float32)))
    if not records:
        raise ValueError("No nominal training case passed the 5 cm / 2° gate")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **{k: np.concatenate([record[k] for record in records]) for k in records[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pack(args.capture, args.out)
