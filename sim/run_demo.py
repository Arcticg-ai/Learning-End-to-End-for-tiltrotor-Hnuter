"""Build a movable Gazebo world and run the verified controller on a reference plan."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "sim"


def read_plan(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def prepare(args):
    rows = read_plan(args.reference)
    if args.case:
        chosen = set(args.case)
        rows = [row for row in rows if row["name"] in chosen]
        if chosen != {row["name"] for row in rows}:
            raise ValueError("Unknown reference case")
    if not rows or len(rows) != len({row["name"] for row in rows}):
        raise ValueError("The selected reference must have unique case names")
    for row in rows:
        if "initial_trim" in row:
            n = len(row["timeline"])
            row["trim"] = [row.pop("initial_trim")] * n
            row["command"] = [row.pop("initial_servo_command")] * n
            row["gain"] = [[[0.] * 25] * 9] * n

    tree = ET.parse(SIM / "world.sdf")
    for node in tree.findall(".//mesh/uri"):
        path = (args.meshes / Path(node.text).name).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing Hnuter mesh {path}")
        node.text = str(path)
    if not args.plugin.is_file():
        raise FileNotFoundError(f"Missing Gazebo plugin {args.plugin}")

    plugin = tree.find('.//plugin[@name="HnuterGazeboRetarget"]')
    plugin.set("filename", str(args.plugin.resolve()))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = out / "plan.json"
    plan.write_text(json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n")
    settings = {"manifest": SIM / "model_manifest.json", "contract": SIM / "protocol/actuator_contract.json",
                "output": out, "plan": plan}
    if args.teacher:
        if any(row.get("split") != "train" for row in rows):
            raise ValueError("Teacher capture requires a training split plan")
        for tag in ("direct_actor", "reference_tracking_actor", "reference_telemetry", "precision_gyro_delay_ticks",
                    "precision_rj1_latch_average", "precision_aligned_actuator_clock"):
            plugin.remove(plugin.find(tag))
        for tag, value in (("record_precision_teacher", "true"),
                           ("total_wrench_policy", ROOT / "training/causal_teacher.json"),
                           ("allocation_geometry", ROOT / "training/geometry.json")):
            ET.SubElement(plugin, tag).text = str(value)
    else:
        actor = args.actor.resolve()
        if actor.suffix == ".gz":
            with gzip.open(actor, "rb") as model, (out / "actor.onnx").open("wb") as copy:
                shutil.copyfileobj(model, copy)
            actor = out / "actor.onnx"
        settings["direct_actor"] = actor
        if args.pwm_no_feedback:
            ET.SubElement(plugin, "use_pwm_servo_target").text = "true"
    if args.servo_response:
        profile = args.servo_response.resolve(strict=True)
        ET.SubElement(plugin, "pwm_servo_response").text = str(profile)
    for key, value in settings.items():
        plugin.find(key).text = str(value)
    world = out / "world.sdf"
    tree.write(world, encoding="utf-8", xml_declaration=True)
    return world, rows


def pose_report(path, rows):
    cases = {row["name"]: {"samples": 0, "position_m": 0., "attitude_deg": 0., "failed": False} for row in rows}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            state = cases[row["case"]]
            state["samples"] += 1
            state["position_m"] = max(state["position_m"], float(row["ref_position_error_m"]))
            state["attitude_deg"] = max(state["attitude_deg"], float(row["ref_attitude_error_deg"]))
            state["failed"] |= bool(int(row["failed"]))
    for row in rows:
        state = cases[row["name"]]
        state["strict"] = (state["samples"] == round(row["test_seconds"] * 100) and not state["failed"]
                           and state["position_m"] <= .05 and state["attitude_deg"] <= 2.)
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plugin", required=True, type=Path)
    p.add_argument("--meshes", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--actor", type=Path, default=ROOT / "models/seed161.onnx.gz")
    p.add_argument("--reference", type=Path, default=ROOT / "examples/compound_reference.json.gz")
    p.add_argument("--case", action="append")
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--pwm-no-feedback", action="store_true", help="Use the latched command as the servo angle observation")
    p.add_argument("--servo-response", type=Path, help="Apply a PWM servo response stress profile")
    p.add_argument("--timeout", type=float, default=180.)
    args = p.parse_args()
    if args.teacher and args.pwm_no_feedback:
        p.error("--pwm-no-feedback is for the deployment actor")
    world, rows = prepare(args)
    env = dict(os.environ, GZ_PARTITION="hnuter_" + uuid.uuid4().hex[:12], GZ_IP="127.0.0.1")
    with (world.parent / "gazebo.log").open("w") as log:
        subprocess.run(["gz", "sim", "-s", "-r", "-v", "2", str(world)], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
    receipt = json.loads((world.parent / "execution.json").read_text())
    if receipt["status"] != "completed":
        raise RuntimeError(f'Gazebo stopped with status {receipt["status"]}')
    report = pose_report(world.parent / "samples.csv", rows)
    (world.parent / "pose_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not args.teacher and all("validation_pulse" not in row for row in rows):
        return int(not all(row["strict"] for row in report.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
