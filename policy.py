"""R18-162u400 in-process controller and 6 kg *diagnostic* output. SI units."""

import ctypes as ct
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / "model.json").read_text())
SHA = "3e6041f8e819d456a2a0cbfffe190edfd8c7f603d743e57bfbfc4d8bbc41be79"
MODEL = BASE / "seed162-update400.onnx"
D = ct.c_double


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_files():
    entries = {}
    for row in (BASE / "SHA256SUMS").read_text().splitlines():
        value, f = row.split("  ", 1)
        if digest(BASE / f) != value:
            raise ValueError("Checksum mismatch: " + f)
        entries[f] = value
    if entries.get(MODEL.name) != SHA or CFG["model_hash"] != SHA:
        raise ValueError("R18 model mismatch")
    for f in [
        "lib/actor.so",
        "lib/libonnxruntime.so.1",
        "model.json",
        "policy.py",
        "stream.py",
        "nuc.py",
    ]:
        if f not in entries:
            raise ValueError("Missing checksum: " + f)
    return len(entries)


class Actor:
    def __init__(self):
        if digest(MODEL) != SHA:
            raise ValueError("Wrong ONNX file")
        self.runtime = ct.CDLL(str(BASE / "lib/libonnxruntime.so.1"))
        m = self.lib = ct.CDLL(str(BASE / "lib/actor.so"))
        m.open_actor.argtypes = [ct.c_char_p]
        m.open_actor.restype = ct.c_void_p
        m.error_text.argtypes = []
        m.error_text.restype = ct.c_char_p
        for f in [m.close_actor, m.reset_actor]:
            f.argtypes = [ct.c_void_p]
            f.restype = None
        m.infer.argtypes = [ct.c_void_p, ct.POINTER(D), ct.POINTER(D)]
        m.infer.restype = ct.c_int
        self.ptr = m.open_actor(bytes(MODEL))
        if not self.ptr:
            raise RuntimeError(m.error_text().decode())

    def close(self):
        if self.ptr:
            self.lib.close_actor(self.ptr)
            self.ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset(self):
        if not self.ptr:
            raise RuntimeError("Closed")
        self.lib.reset_actor(self.ptr)

    def step(self, row):
        if len(row) != 29 or not self.ptr:
            raise ValueError("Expected 29 fields and a live controller")
        out = (D * 97)()
        if self.lib.infer(self.ptr, (D * 29)(*row), out):
            raise ValueError(self.lib.error_text().decode())
        return out[:84], out[84:93], out[93:97]


def clip(i, x):
    return max(CFG["lower"][i], min(CFG["upper"][i], x))


def decode(servo, motor, offset):
    if (
        len(servo) != 4
        or len(motor) != 5
        or not all(math.isfinite(x) and abs(x) <= 1 for x in [*motor, *servo])
        or min(motor[:4]) < 0
    ):
        raise ValueError("invalid actuator echo")
    q = [
        u * math.pi / (1 if j < 2 else 2) + (offset if j < 2 else 0.0)
        for j, u in enumerate(servo)
    ]
    if any(clip(i, x) != x for i, x in enumerate(q)):
        raise ValueError("offset outside joint range")
    u = motor[4]
    tail = 12.78 * u ** (1 / 0.55) if u >= 0 else -6.04 * (-u) ** (1 / 0.68)
    return q + [43.74256837098692 * v * v for v in motor[:4]] + [tail]


class Observer:
    def __init__(self):
        self.q = None

    def update(self, echo):
        result = []
        for j in range(4):
            b = j % 2 * 2
            sag = (
                CFG["sag"][j] * sum(echo[4 + b : 6 + b]) / sum(CFG["center"][b : b + 2])
            )
            if self.q is None:
                x = echo[j] - sag
            else:
                step = -math.expm1(-0.01 / CFG["tau"][j]) * (
                    self.held[j] - sag - self.q[j]
                )
                limit = CFG["rate"][j] * 0.01
                x = self.q[j] + max(-limit, min(limit, step))
            result.append(clip(j, x))
        self.held = echo[:4]
        self.q = result
        return result


def mv(matrix, v):
    return [sum(a * b for a, b in zip(row, v, strict=True)) for row in matrix]


def preview(echo, policy, k):
    if k <= 0:
        return 0.0, 0.0, echo[:]
    if k >= 100:
        return 1.0, 1.0, policy[:]
    t = k / 100.0
    alpha = t**3 * (10.0 - 15.0 * t + 6.0 * t * t)
    z = t * t * (3.0 - 2.0 * t)
    delta = [y - x for x, y in zip(echo, policy, strict=True)]
    effort = mv(CFG["allocator"], mv(CFG["jacobian"], delta))
    return (
        alpha,
        z,
        [
            clip(i, echo[i] + alpha * m + z * (delta[i] - m))
            for i, m in enumerate(effort)
        ],
    )


class Diagnostic:
    """Own exactly one actor history. No command publisher or control state."""

    def __init__(self, actor):
        self.actor = actor
        self.reset()

    def reset(self):
        self.actor.reset()
        self.observer = Observer()
        self.count = 0
        self.last_us = None
        self.ref = None

    def evaluate(self, t, state, echo):
        if self.last_us is not None and t - self.last_us != 10000:
            self.reset()
            raise ValueError("grid discontinuity")
        self.last_us = t
        p, q, v, g = state
        if self.count <= 300:
            self.ref = (*p, *q)
        est = self.observer.update(echo)
        obs, action, servo = self.actor.step(
            [t / 1.0e6, *p, *q, *v, *g, *est, *echo[:4], *self.ref]
        )
        raw = servo + [
            x + 0.5 * y for x, y in zip(CFG["center"], action[4:], strict=True)
        ]
        net = [clip(i, x) for i, x in enumerate(raw)]
        k = self.count - 500
        a, z, y = preview(echo, net, k)
        self.count += 1
        err = 2 * math.degrees(
            math.acos(
                min(1.0, abs(sum(x * y for x, y in zip(q, self.ref[3:], strict=True))))
            )
        )
        return {
            "frame": self.count,
            "reference": self.ref,
            "echo": echo,
            "estimated_rad": est,
            "action": action,
            "previous_action": obs[19:28],
            "r18": net,
            "alpha": a,
            "zeta": z,
            "preview": y,
            "preview_k": k,
            "angle_deg": err,
            "position_m": math.dist(p, self.ref[:3]),
            "clipped": raw != net,
            "servo_delta_deg": max(
                math.degrees(abs(x - y)) for x, y in zip(net[:4], echo[:4], strict=True)
            ),
            "main_delta_N": sum(net[4:8]) - sum(echo[4:8]),
            "tail_delta_N": net[8] - echo[8],
        }
