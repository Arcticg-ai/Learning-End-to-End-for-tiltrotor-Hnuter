"""Offline verification. No ROS installation or transport is required."""

import csv
import gzip
import json
import math
import os
from time import perf_counter_ns

from policy import BASE, Actor, Diagnostic, decode
from stream import ECHO, Buffer, Point, Schedule, slerp

OLD = (
    9.50403862070108,
    9.50312109006052,
    9.574753650741046,
    9.550369841589356,
    6.030695047452663,
)


def require(ok, label):
    if not ok:
        raise RuntimeError("self-test: " + label)


def close(x, y, limit):
    err = max(abs(a - b) for a, b in zip(x, y, strict=True))
    require(math.isfinite(err) and err <= limit, f"error {err} > {limit}")
    return err


def rejected(fn, why):
    try:
        fn()
    except ValueError as e:
        require(why in str(e), str(e))
        return
    raise RuntimeError("accepted " + why)


def align_checks():
    goal = 2000000
    end = 900000

    def feed(bench=False, armed=False):
        b = Buffer(bench)
        for name, vals in [
            ("att", (1, 0, 0, 0)),
            ("gyro", (1, 2, 3)),
            ("pos", (2, 4, 6, 8, 10, 12)),
        ]:
            for i in [-5000, 5000]:
                b.put(name, Point(goal + i, goal + i + 310, end - 12000 + i, vals))
        b.put("status", Point(goal, goal, end - 10000, (2 if armed else 1, 2, 0)))
        if not bench:
            for name, vals in [
                ("servo", (0, 0, 0, 0)),
                ("motor", (0.55, 0.55, 0.55, 0.55, -0.2)),
            ]:
                b.put(name, Point(goal - 5000, goal - 5000, end - 11000, vals))
        return b

    b = feed()
    state, echo = b.sample(goal, end, {})
    require(echo[-1] < 0, "reversible tail")
    close(state[0], (4, 2, -6), 1e-9)
    close(state[2], (10, 8, -12), 1e-9)
    close(state[3], (1, -2, -3), 1e-9)
    close(state[1], (math.sqrt(0.5), 0, 0, math.sqrt(0.5)), 1e-9)
    close(slerp((1, 0, 0, 0), (-1, 0, 0, 0), 0.5), (1, 0, 0, 0), 1e-9)
    require(not b.put("att", b.q["att"][-1]), "duplicate")
    rejected(
        lambda: feed(True, True).sample(goal, end, {}), "fixture.requires_disarmed"
    )
    feed(True).sample(goal, end, {})
    b = feed()
    b.q["att"].pop()
    rejected(lambda: b.sample(goal, end, {}), "att.no_right")
    b.put("att", Point(goal + 10000, goal + 10000, end, (1, 0, 0, 0)))
    rejected(lambda: b.sample(goal, end, {}), "att.span")
    b = feed()
    b.q["gyro"].pop()
    b.put("gyro", Point(goal + 5000, goal + 5000, end + 1, (0, 0, 0)))
    rejected(lambda: b.sample(goal, end, {}), "gyro.no_right")
    b = feed()
    b.q["servo"].clear()
    b.put("servo", Point(goal, goal, end - 200, (0, 0, 0, 0)))
    rejected(lambda: b.sample(goal, end, {}), "echo.unpaired")
    b = feed()
    b.put("pos", Point(goal + 15000, goal + 15000, end, (0,) * 6, (1,)))
    rejected(lambda: b.sample(goal, end, {}), "pos.state_reset")
    b = feed()
    b.put("gyro", Point(goal - 8000, goal - 8000, end, (0, 0, 0)))
    rejected(lambda: b.sample(goal, end, {}), "gyro.timestamp_reset")
    b = feed()
    b.put("gyro", Point(goal + 8000, goal + 8000, end, (0, 0, math.nan)))
    rejected(lambda: b.sample(goal, end, {}), "gyro.invalid")
    b = feed()
    b.q["pos"].pop()
    diag = {}
    b.sample(goal, end, diag)
    require(diag["position_hold_us"] == 5000, "50 Hz position")
    s = Schedule(end, goal + 15000)
    require(s.tick(end, goal + 15000)["goal_us"] == goal, "alignment")
    require(s.tick(end + 21000, goal + 36000)["skipped"] == 1, "missed deadline")
    require(s.tick(end + 33001, goal + 48001)["reason"] == "scheduler.late", "late")
    require(s.tick(end + 40000, goal + 58000)["reason"] == "clock.jump", "jump")
    rejected(lambda: decode([0.0] * 4, [0.5] * 4 + [float("nan")], 0), "invalid")
    rejected(lambda: decode([0.0] * 4, [-0.1] + [0.5] * 4, 0), "invalid")


def selftest():
    require(not os.sched_getaffinity(0) & {4, 5}, "reserved CPU")
    align_checks()
    cost = []
    with Actor() as actor:
        worst = 0
        with gzip.open(BASE / "fixtures/golden.csv.gz", "rt") as inp:
            for row in csv.reader(inp):
                v = list(map(float, row))
                t = perf_counter_ns()
                o, u, q = actor.step(v[:29])
                cost.append((perf_counter_ns() - t) / 1000)
                worst = max(worst, close(o + u + q, v[29:], 5e-5))
        require(len(cost) == 359, "golden rows")
        rejected(lambda: actor.step(v[:29]), "100 Hz")
        first = []
        for path in sorted((BASE / "fixtures").glob("start_*.json")):
            actor.reset()
            r = json.loads(path.read_text())
            o, u, q = actor.step(r["original_input"])
            old = q + [x + 0.5 * y for x, y in zip(OLD, u[4:], strict=True)]
            first.append(close(old, r["original_output"], 1e-5))
        for pitch in (0.0, 0.05, -0.1):
            diag = Diagnostic(actor)
            echo = decode(ECHO["servo"], ECHO["motor"], 0.0)
            state = (
                (0.0, 0.0, 1.0),
                (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            )
            prev = [0.0] * 9
            for k in range(620):
                packet = diag.evaluate(1000000 + k * 10000, state, echo)
                require(packet["estimated_rad"] != echo[:4], "estimator copied command")
                if k <= 500:
                    close(packet["preview"], echo, 0.0)
                if k >= 600:
                    close(packet["preview"], packet["r18"], 0.0)
                if k == 550:
                    require(packet["alpha"] == packet["zeta"] == 0.5, "midpoint")
                close(packet["previous_action"], prev, 0.0)
                prev = packet["action"]
            rejected(
                lambda d=diag, s=state, e=echo: d.evaluate(7210000, s, e),
                "grid discontinuity",
            )
            close(diag.evaluate(7220000, state, echo)["previous_action"], [0] * 9, 0.0)
    print(
        json.dumps(
            {
                "result": "PASS",
                "original_frames": len(cost),
                "max_golden_error": worst,
                "original_nuc_first_frame_errors": first,
                "preview_frames": 1860,
                "actor_us_p99": sorted(cost)[-4],
                "cpus": sorted(os.sched_getaffinity(0)),
                "transport": "none",
            },
            indent=2,
        )
    )
    return 0
