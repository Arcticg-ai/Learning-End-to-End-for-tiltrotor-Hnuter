"""Verify the Hnuter comparison archive locally. No flight, Gazebo or training."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXTRA = HERE / "g3-joint-ppo/input-scaling"
SIZES = {"track": 6, "hold": 3, "pulse": 5, "fast": 6, "goal": 100}
STANDARD = {"R18", "A", "S161", "DLS", "G4_0"} | {
    f"G{i}_{s}" for i in (1, 2, 3) for s in (0, 161, 162, 163)
}
SCALED = {"PrePPO_fix", "Init_161", "Init_162", "Init_163"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def data(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_graph(payload, item):
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load_model_from_string(payload))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(payload, sess_options=options, providers=["CPUExecutionProvider"])
    for key, tensors in (("inputs", session.get_inputs()), ("outputs", session.get_outputs())):
        actual = [dict(name=t.name, shape=t.shape, type=t.type) for t in tensors]
        check(actual == item[key], f"{item['path']} {key}")


def scores(path, expected):
    table = rows(path)
    index = {r["model"]: r for r in table}
    check(len(table) == len(index) and set(index) == expected, f"unexpected model list in {path}")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", action="store_true", help="Also check graphs and load each in ONNX Runtime")
    parser.add_argument("--extract", metavar="MODEL", help="Write one verified model, e.g. G3_162")
    parser.add_argument("--output", type=Path, help="New .onnx file for --extract")
    opts = parser.parse_args()
    if bool(opts.extract) != bool(opts.output):
        parser.error("use --extract MODEL and --output NEWFILE.onnx together")
    if opts.extract and opts.extract not in (STANDARD | SCALED) - {"DLS"}:
        parser.error("choose an ONNX model ID from common_120.csv or goals_100.csv")

    expected = scores(HERE / "common_120.csv", STANDARD)
    expected.update(scores(EXTRA / "goals_100.csv", SCALED))
    plans, models, names = {}, set(), set()
    total = 0
    extraction = None
    for manifest in sorted(HERE.rglob("models.json")):
        folder = manifest.parent
        roster = data(manifest)
        trials = rows(folder / "cases.csv")
        check(set(roster) == {r["model"] for r in trials}, f"trial coverage in {folder}")
        for label, spec in roster.items():
            check(label not in names and label in expected, f"unknown or repeated model {label}")
            check((label in SCALED) == (folder == EXTRA), f"group mismatch {label}")
            names.add(label)
            summary = expected[label]
            path = (ROOT / spec["path"]).resolve()
            check(ROOT in path.parents and spec["path"] == summary["path"], f"invalid path {label}")
            if label == "DLS":
                payload = path.read_bytes()
                check(spec["mode"] == "stress_native_dls=true", label)
            else:
                payload = gzip.decompress(path.read_bytes())
                check(path not in models, f"duplicate model path {label}")
                models.add(path)
                check(spec["inputs"][0]["shape"][-1] == (84 if label == "R18" else 103), label)
                check(spec["outputs"][0]["shape"][-1] == 9, label)
            check(digest(payload) == spec["sha256"] == summary["sha256"], f"SHA-256 mismatch {label}")
            if opts.onnx and label != "DLS":
                verify_graph(payload, spec)
            if label == opts.extract:
                extraction = payload

            subset = [r for r in trials if r["model"] == label]
            total += len(subset)
            sizes = {"goal": 100} if label in SCALED else SIZES
            check(dict(Counter(r["group"] for r in subset)) == sizes, f"case counts {label}")
            mapping = {(r["group"], r["case"]): r["plan_sha"] for r in subset}
            check(len(mapping) == len(subset), f"duplicate cases {label}")
            check(all(re.fullmatch("[0-9a-f]{64}", h) for h in mapping.values()), f"plan hash {label}")
            plans[label] = mapping
            for r in subset:
                check(r["passed"] in ("0", "1") and int(r["passed"]) <= int(r["complete"]),
                      f"completion {label} {r['case']}")
            for category in sizes:
                count = sum(int(r["passed"]) for r in subset if r["group"] == category)
                check(count == int(summary[category]), f"{label} {category} count")
            if label in SCALED:
                check(sum(int(r["complete"]) for r in subset) == int(summary["goal_complete"]), label)
    check(names == STANDARD | SCALED, "missing model")
    reference = plans["R18"]
    for label, mapping in plans.items():
        wanted = {k: v for k, v in reference.items() if label in STANDARD or k[0] == "goal"}
        check(mapping == wanted, f"plan set mismatch {label}")

    design_dir = HERE / "source/factorial"
    for f, expected_hash in data(design_dir / "design.json")["source"].items():
        check(digest((design_dir / f).read_bytes()) == expected_hash, f"training source changed {f}")
    for arm in range(1, 5):
        ppo = data(next(HERE.glob(f"g{arm}-*/ppo.json")))
        checks = ppo["optimizer_audit"]
        check(set(checks) == (set() if arm == 4 else {"161", "162", "163"}), f"seeds G{arm}")
        for seed, audit in checks.items():
            delta = audit["delta"]
            check((delta["outer"] > 0) == (arm in (1, 3)), f"outer G{arm} {seed}")
            check((delta["allocation"] > 0) == (arm in (2, 3)), f"allocation G{arm} {seed}")
            check(delta["static"] == 0 and audit["updates"] == 160, f"updates G{arm} {seed}")
    print(f"OK: {len(models)} ONNX files, native DLS, {len(STANDARD)} x 120 + {len(SCALED)} x 100 = {total} trial rows")
    if opts.output:
        check(extraction is not None, "missing extraction")
        with opts.output.open("xb") as f:
            f.write(extraction)
        print(f"Extracted {opts.extract} to {opts.output}")


if __name__ == "__main__":
    main()
