"""NUC receive-only inference. No PX4 command or mode interface."""

import os
import sys


def pin():
    cpus = os.sched_getaffinity(0) - {4, 5}
    if not cpus:
        raise SystemExit("No allowed CPU outside reserved CPUs 4,5")
    os.sched_setaffinity(0, cpus)
    return sorted(os.sched_getaffinity(0))


if __name__ == "__main__":
    pin()

import argparse
import json
import math
import signal
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from policy import BASE, SHA, Actor, Diagnostic, verify_files
from stream import DELAY, STEP, TOPICS, Buffer, Gap, Schedule, unpack


def mono():
    return time.monotonic_ns() // 1000


def wall():
    return time.time_ns() // 1000


def save(file, data):
    file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def quantiles(values):
    v = sorted(values)
    if not v:
        return {}
    return {
        k: v[math.ceil(len(v) * p) - 1]
        for k, p in (("p50", 0.5), ("p99", 0.99), ("max", 1.0))
    }


class Stats:
    def __init__(self):
        self.frames = self.longest = self.invalid = self.skipped = self.preview = (
            self.gaps
        ) = 0
        self.reasons = Counter()
        self.cost = []
        self.late = []
        self.dt = []
        self.holds = []
        self.last = None

    def add(self, r):
        self.skipped += r["skipped"]
        self.late.append(r["late_us"] + r["skipped"] * STEP)
        if "infer_end_us" in r:
            self.cost.append(r["infer_end_us"] - r["infer_start_us"])
        if r["reason"]:
            self.reasons[r["reason"]] += 1
            if self.last is not None:
                self.gaps += 1
            self.last = None
            self.invalid += 1
            return
        if self.last is not None:
            self.dt.append(r["goal_us"] - self.last)
        self.last = r["goal_us"]
        self.frames += 1
        self.longest = max(self.longest, r["frame"])
        self.preview += int(r["preview_k"] >= 100)
        if r.get("position_hold_us", 0):
            self.holds.append(r["position_hold_us"])

    def report(self):
        return {
            "valid": self.frames,
            "invalid": self.invalid,
            "skipped_slots": self.skipped,
            "breaks_after_valid": self.gaps,
            "longest_consecutive": self.longest,
            "preview_full_frames": self.preview,
            "reasons": dict(self.reasons),
            "inference_us": quantiles(self.cost),
            "lateness_us": quantiles(self.late),
            "observation_interval_us": quantiles(self.dt),
            "position_hold_us": quantiles(self.holds),
        }


def cycle(schedule, buf, diag, now, utc):
    r = schedule.tick(now, utc)
    try:
        if r["reason"]:
            if r["reason"] == "clock.jump":
                buf.clear("clock.resync")
            raise Gap(r["reason"])
        state, echo = buf.sample(r["goal_us"], r["deadline_us"], r)
        r["state"] = state
        r["infer_start_us"] = mono()
        result = diag.evaluate(r["goal_us"], state, echo)
        r["infer_end_us"] = mono()
        if r["infer_end_us"] >= r["deadline_us"] + STEP:
            raise Gap("tick.overrun")
        r.update(result)
    except ValueError as e:
        diag.reset()
        r["reason"] = str(e)
    return r


def live(args):
    try:
        import px4_msgs.msg as msgs
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    except ImportError as exc:
        raise SystemExit(
            f"ROS 2 or px4_msgs unavailable: {exc}. Source the matching ROS 2 and px4_msgs workspaces."
        )
    bench = args.mode == "bench"
    buf = Buffer(bench, math.radians(args.primary_deg))
    topics = {k: args.prefix + "/fmu/out/" + TOPICS[k][0] for k in buf.keys}
    meta = {
        "version": "R18-6kg-NUC-v2",
        "mode": args.mode,
        "echo": "model_trim" if bench else "reported",
        "model_sha256": SHA,
        "read_only": True,
        "cpus": pin(),
        "period_us": STEP,
        "delay_us": DELAY,
        "primary_deg": args.primary_deg,
        "ros": os.getenv("ROS_DISTRO"),
        "domain": os.getenv("ROS_DOMAIN_ID", "0"),
        "topics": topics,
        "start_utc": datetime.now(timezone.utc).isoformat(),
    }
    directory = args.out.expanduser().resolve() / (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_" + args.mode
    )
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(directory / "session.json", meta)
    print(
        f"READ ONLY | {args.mode} | echo={meta['echo']} | CPU {meta['cpus']} | {directory}",
        flush=True,
    )
    print(json.dumps(topics), flush=True)
    stop = threading.Event()
    errors = []
    stats = Stats()

    def receive(key, msg):
        rx = mono()
        try:
            buf.put(key, unpack(key, msg, rx))
        except (ValueError, TypeError, AttributeError, OverflowError) as e:
            buf.reject(key, str(e) if isinstance(e, Gap) else key + ".format")

    def spin():
        try:
            while not stop.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.05)
        except Exception as err:  # noqa: BLE001 - propagate executor failures into the session report
            if not stop.is_set():
                errors.append(repr(err))
        finally:
            stop.set()

    rclpy.init(args=[])
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    node = Node(
        "hnuter_r18_observer",
        enable_rosout=False,
        start_parameter_services=False,
        use_global_arguments=False,
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    qos = QoSProfile(
        depth=16,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )
    thread = threading.Thread(target=spin, name="px4_rx", daemon=True)
    try:
        for key, topic in topics.items():
            typ = getattr(msgs, TOPICS[key][1])
            expected = 1 if key in ("status", "pos") else 0
            if getattr(typ, "MESSAGE_VERSION", 0) != expected:
                raise RuntimeError("px4_msgs version mismatch: " + topic)
            node.create_subscription(
                typ, topic, lambda msg, k=key: receive(k, msg), qos
            )
        with (
            Actor() as actor,
            (directory / "ticks.jsonl").open("x", buffering=65536) as log,
        ):
            diag = Diagnostic(actor)
            thread.start()
            start = mono()
            schedule = Schedule(start, wall())
            print_at = start + 1000000
            previous_done = start
            while not stop.is_set():
                now = mono()
                if now < schedule.next:
                    stop.wait((schedule.next - now) / 1e6)
                    continue
                if args.seconds and now - start >= args.seconds * 1.0e6:
                    break
                row = cycle(schedule, buf, diag, now, wall())
                row["echo_mode"] = meta["echo"]
                row["arrivals"] = buf.drain()
                row["prior_tick_done_us"] = previous_done
                row["total_late_us"] = row["late_us"] + row["skipped"] * STEP
                stats.add(row)
                log.write(
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                )
                if now >= print_at:
                    log.flush()
                    print_at = now + 1000000
                    print(
                        f"read-only | slot {row['slot']} | ok {stats.frames} | consecutive {row.get('frame', 0)} | {row['reason'] or 'observing'}",
                        flush=True,
                    )
                previous_done = mono()
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(2)
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        summary = {
            **meta,
            **stats.report(),
            "received": dict(buf.stats),
            "receiver_errors": errors,
        }
        save(directory / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    if errors or not stats.frames:
        return 2
    if not stats.preview:
        return 3
    if stats.gaps or stats.skipped:
        return 4
    return 0


def replay(folder):
    stats = Stats()
    meta = json.loads((folder / "session.json").read_text())
    last = None
    with Actor() as actor:
        diag = Diagnostic(actor)
        with (folder / "ticks.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                stats.add(row)
                if row["reason"]:
                    diag.reset()
                    last = None
                    continue
                if last is not None and row["goal_us"] - last != STEP:
                    raise ValueError("Grid broken")
                last = row["goal_us"]
                result = diag.evaluate(last, row["state"], row["echo"])
                for key in (
                    "r18",
                    "estimated_rad",
                    "preview",
                    "action",
                    "previous_action",
                ):
                    if any(
                        abs(a - b) > 1e-5
                        for a, b in zip(result[key], row[key], strict=True)
                    ):
                        raise ValueError(f"Mismatch at slot {row['slot']} field {key}")
    print(json.dumps(dict(mode=meta["mode"], **stats.report()), indent=2))
    return 0 if stats.frames else 2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    sub.add_parser("verify")
    sub.add_parser("self-test")
    sub.add_parser("replay").add_argument("directory", type=Path)
    for mode in ["bench", "live"]:
        p = sub.add_parser(mode)
        p.add_argument("--seconds", type=float, default=60.0, help="0 = until Ctrl+C")
        p.add_argument("--out", type=Path, default=BASE / "runs")
        p.add_argument("--prefix", default="", help="Vehicle namespace before /fmu/out")
        p.add_argument("--primary-deg", type=int, choices=[0, 9], default=0)
    a = cli.parse_args()
    count = verify_files()
    if a.mode == "verify":
        print(f"{count} files OK")
        return 0
    if a.mode == "self-test":
        from checks import selftest

        return selftest()
    if a.mode == "replay":
        return replay(a.directory)
    if not math.isfinite(a.seconds) or a.seconds < 0:
        cli.error("Invalid duration")
    if a.prefix and (
        not a.prefix.startswith("/")
        or a.prefix.endswith("/")
        or "//" in a.prefix
        or "/fmu" in a.prefix
    ):
        cli.error("Invalid prefix")
    return live(a)


if __name__ == "__main__":
    sys.exit(main())
