"""Asynchronous timestamp alignment. Times are integer microseconds."""

from collections import Counter, deque
from dataclasses import dataclass
from math import acos, isfinite, sin, sqrt
from threading import RLock

from policy import CFG, decode

STEP = 10000
DELAY = 15000
TOPICS = {
    "att": ("vehicle_attitude", "VehicleAttitude"),
    "gyro": ("vehicle_angular_velocity", "VehicleAngularVelocity"),
    "pos": ("vehicle_local_position_v1", "VehicleLocalPosition"),
    "status": ("vehicle_status_v1", "VehicleStatus"),
    "motor": ("actuator_motors", "ActuatorMotors"),
    "servo": ("actuator_servos", "ActuatorServos"),
}
CHANNELS = {"att": 4, "gyro": 3, "pos": 6, "status": 3, "servo": 4, "motor": 5}
ECHO = CFG["bench"]


@dataclass(frozen=True)
class Point:
    src: int
    pub: int
    rx: int
    value: tuple
    reset: tuple = ()

    def times(self):
        return (self.src, self.pub, self.rx)


class Gap(ValueError):
    pass


def unit(q):
    n = sum(x * x for x in q)
    if not isfinite(n) or abs(n - 1) > 0.002:
        raise Gap("att.norm")
    return tuple(x / sqrt(n) for x in q)


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))


def slerp(a, b, t):
    d = sum(x * y for x, y in zip(a, b, strict=True))
    if d < 0:
        b = tuple(-x for x in b)
        d = -d
    if d > 0.9995:
        return unit(lerp(a, b, t))
    theta = acos(d)
    return unit(
        tuple(
            (x * sin((1 - t) * theta) + y * sin(t * theta)) / sin(theta)
            for x, y in zip(a, b, strict=True)
        )
    )


def frames(p, q, g):
    # q_ENU_FLU = q_ENU_NED * q_NED_FRD * q_FRD_FLU
    w, x, y, z = q
    a = sqrt(0.5)
    return (
        (p[1], p[0], -p[2]),
        unit((a * (w + z), a * (x + y), a * (x - y), a * (w - z))),
        (p[4], p[3], -p[5]),
        (g[0], -g[1], -g[2]),
    )


def unpack(name, m, rx):
    pub = int(m.timestamp)
    src = int(getattr(m, "timestamp_sample", 0))
    reset = ()
    if name == "att":
        v = m.q
        reset = (int(m.quat_reset_counter),)
    elif name == "gyro":
        v = m.xyz
    elif name == "pos":
        if not all((m.xy_valid, m.z_valid, m.v_xy_valid, m.v_z_valid)):
            raise Gap("pos.invalid")
        v = (m.x, m.y, m.z, m.vx, m.vy, m.vz)
        reset = tuple(
            int(getattr(m, k + "_reset_counter"))
            for k in ("xy", "z", "vxy", "vz", "heading")
        )
    elif name == "status":
        src = pub
        v = (int(m.arming_state), int(m.nav_state), int(m.failsafe))
    elif name in ("motor", "servo"):
        # Both echoes are latched by matching PX4 publication timestamp.
        src = pub
        v = m.control[: CHANNELS[name]]
        if name == "motor" and int(m.reversible_flags) != 16:
            raise Gap("motor.reverse_flags")
    else:
        raise Gap("unknown")
    return Point(src, pub, rx, tuple(map(float, v)), reset)


class Buffer:
    def __init__(self, bench=False, offset=0.0):
        self.lock = RLock()
        self.bench = bench
        self.offset = offset
        self.keys = tuple(k for k in TOPICS if not (bench and k in ("servo", "motor")))
        self.q = {k: deque(maxlen=128) for k in self.keys}
        self.stats = Counter()
        self.fault = None
        self.arrivals = deque(maxlen=2048)

    def drain(self):
        with self.lock:
            entries = list(self.arrivals)
            self.arrivals.clear()
            return entries

    def clear(self, why):
        with self.lock:
            for buf in self.q.values():
                buf.clear()
            self.fault = why
            self.stats[why] += 1

    def reject(self, k, why):
        with self.lock:
            self.q[k].clear()
            self.fault = why
            self.stats[why] += 1

    def put(self, k, p):
        with self.lock:
            q = self.q[k]
            if len(self.arrivals) == self.arrivals.maxlen:
                self.stats["timing_buffer_overruns"] += 1
            self.arrivals.append((k, p.src, p.pub, p.rx))
            if (
                len(p.value) != CHANNELS[k]
                or not all(map(isfinite, p.value))
                or not 0 < p.src <= p.pub
                or p.rx <= 0
                or p.pub - p.src > 100000
            ):
                self.reject(k, k + ".invalid")
                return False
            if k == "att" and abs(sum(x * x for x in p.value) - 1) > 0.002:
                self.reject(k, "att.norm")
                return False
            if q:
                old = q[-1]
                if p.pub < old.pub or p.src < old.src or p.rx < old.rx:
                    self.clear(k + ".timestamp_reset")
                    return False
                if p.reset != old.reset or (k == "status" and p.value != old.value):
                    self.clear(k + ".state_reset")
                elif old.src == p.src or old.pub == p.pub:
                    self.stats[k + ".duplicate"] += 1
                    return False
            if q and k in ("att", "gyro"):
                delta = p.src - q[-1].src
                rx_gap = p.rx - q[-1].rx
                self.stats[k + ".max_receive_interval_us"] = max(
                    self.stats[k + ".max_receive_interval_us"], rx_gap
                )
                if rx_gap > 12000:
                    self.stats[k + ".receive_gt_12ms"] += 1
                if delta > 8000:
                    self.stats[k + ".interval_gt_8ms"] += 1
                self.stats[k + ".max_interval_us"] = max(
                    self.stats[k + ".max_interval_us"], delta
                )
            self.stats[k] += 1
            q.append(p)
            return True

    def sample(self, goal, deadline, detail):
        with self.lock:
            if self.fault:
                reason, self.fault = self.fault, None
                raise Gap(reason)
            buffers = {
                k: tuple(x for x in reversed(q) if x.rx <= deadline)
                for k, q in self.q.items()
            }
        detail["latest"] = {k: v[0].times() for k, v in buffers.items() if v}
        for k in self.keys:
            if not buffers[k]:
                raise Gap(k + ".missing")
            if abs(buffers[k][0].pub - goal) > 3000000:
                raise Gap(k + ".clock_domain")
        status = buffers["status"][0]
        detail["status"] = status.value
        if (
            deadline - status.rx > 1000000
            or not -DELAY - 2000 <= goal - status.pub <= 1000000
        ):
            raise Gap("status.stale")
        if self.bench and status.value[0] != 1:
            raise Gap("fixture.requires_disarmed")

        def interp(k):
            seq = buffers[k]
            left = next((x for x in seq if x.src <= goal), None)
            right = next((x for x in reversed(seq) if x.src >= goal), None)
            if not left:
                raise Gap(k + ".no_left")
            if goal - left.src > (30000 if k == "pos" else 12000):
                raise Gap(k + ".stale")
            if right is None:
                if k != "pos":
                    raise Gap(k + ".no_right")
                detail["position_hold_us"] = goal - left.src
                right = left
            if right.src - left.src > (35000 if k == "pos" else 12000):
                raise Gap(k + ".span")
            detail[k] = [left.times(), right.times()]
            if right.src == left.src:
                return unit(left.value) if k == "att" else left.value
            t = (goal - left.src) / (right.src - left.src)
            if k == "att":
                return slerp(unit(left.value), unit(right.value), t)
            return lerp(left.value, right.value, t)

        att = interp("att")
        gyro = interp("gyro")
        pos = interp("pos")
        if self.bench:
            motor, servo = ECHO["motor"], ECHO["servo"]
        else:
            motors = {p.pub: p for p in buffers["motor"] if p.pub <= goal}
            serv = next((p for p in buffers["servo"] if p.pub in motors), None)
            if serv is None:
                raise Gap("echo.unpaired")
            mot = motors[serv.pub]
            detail["motor"] = mot.times()
            detail["servo"] = serv.times()
            if goal - serv.pub > 30000:
                raise Gap("echo.stale")
            servo, motor = serv.value, mot.value
        detail["normalized_echo"] = [*servo, *motor]
        return frames(pos, att, gyro), decode(servo, motor, self.offset)


class Schedule:
    """Never catch up skipped deadlines. Map the source clock once per epoch."""

    def __init__(self, monotonic_us, wall_us):
        self.next = monotonic_us
        self.epoch = wall_us - monotonic_us
        self.seq = 0

    def tick(self, now, wall):
        if now < self.next:
            raise ValueError("early tick")
        skipped = (now - self.next) // STEP
        deadline = self.next + skipped * STEP
        self.next = deadline + STEP
        self.seq += skipped + 1
        reason = ""
        if abs(wall - now - self.epoch) > 2000:
            self.epoch = wall - now
            reason = "clock.jump"
        elif skipped:
            reason = "scheduler.skip"
        elif now - deadline > 3000:
            reason = "scheduler.late"
        return {
            "slot": self.seq,
            "goal_us": deadline + self.epoch - DELAY,
            "deadline_us": deadline,
            "consume_us": now,
            "late_us": now - deadline,
            "skipped": skipped,
            "reason": reason,
        }
