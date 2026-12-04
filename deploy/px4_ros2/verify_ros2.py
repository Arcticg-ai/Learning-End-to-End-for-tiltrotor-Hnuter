#!/usr/bin/env python3
"""Replay Gazebo telemetry through ROS 2 and exercise PX4 packets on isolated test topics."""

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

import rclpy
from nav_msgs.msg import Odometry
from px4_msgs.msg import ActuatorMotors, ActuatorServos, OffboardControlMode, VehicleOdometry, VehicleStatus
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64MultiArray


PREFIX = "/pwm_verify_bridge"
NED_FROM_ENU = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
FLU_FROM_FRD = np.diag([1., -1., -1.])


def case_rows(path, name, size):
    with path.open() as stream:
        return list(itertools.islice((r for r in csv.DictReader(stream) if r["case"] == name), size))


def numeric(row, keys):
    return np.array([float(row[k]) for k in keys])


def put_xyz(message, values):
    message.x, message.y, message.z = map(float, values)


def px4_remap(topic, msg, endpoint):
    version = f"_v{msg.MESSAGE_VERSION}" if msg.MESSAGE_VERSION else ""
    return f"/fmu/out/{topic}{version}:={PREFIX}/{endpoint}"


def replay(run, manifest, case, steps, body_velocity=False):
    plan = next(row for row in json.loads((run / "plan.json").read_text()) if row["name"] == case)
    initial = plan["command"][0] + plan["trim"][0][4:]
    com = np.asarray(manifest["base_link_com_urdf_m"])
    ref_rows = case_rows(run / "reference_inputs.csv", case, steps)
    states = case_rows(run / "samples.csv", case, steps)
    actuators = case_rows(run / "actuators.csv", case, 4 * steps)[::4]
    frames = []
    for row, state, actuator in zip(ref_rows, states, actuators, strict=True):
        q_body = Rotation.from_quat(numeric(state, ["qx", "qy", "qz", "qw"]))
        ned_from_frd = NED_FROM_ENU @ q_body.as_matrix() @ FLU_FROM_FRD
        q = Rotation.from_matrix(ned_from_frd).as_quat()
        odom = VehicleOdometry()
        odom.pose_frame = VehicleOdometry.POSE_FRAME_NED
        odom.position = (NED_FROM_ENU @ numeric(state, ["x", "y", "z"])).tolist()
        odom.q = np.roll(q, 1).tolist()
        omega = numeric(row, ["wx", "wy", "wz"])
        v_origin = numeric(row, ["vx", "vy", "vz"]) - np.cross(omega, q_body.apply(com))
        v_ned = NED_FROM_ENU @ v_origin
        odom.velocity_frame = (VehicleOdometry.VELOCITY_FRAME_BODY_FRD if body_velocity
                               else VehicleOdometry.VELOCITY_FRAME_NED)
        odom.velocity = (ned_from_frd.T @ v_ned if body_velocity else v_ned).tolist()
        odom.angular_velocity = (ned_from_frd.T @ NED_FROM_ENU @ omega).tolist()

        goal = numeric(row, [f"obs{i}" for i in range(90, 103)])
        ref = Odometry()
        ref.header.frame_id, ref.child_frame_id = "enu", "base_link"
        put_xyz(ref.pose.pose.position, goal[:3])
        q_ref = np.roll(goal[3:7], -1)
        ref.pose.pose.orientation.x, ref.pose.pose.orientation.y, ref.pose.pose.orientation.z, ref.pose.pose.orientation.w = map(float, q_ref)
        inv = Rotation.from_quat(q_ref).inv()
        put_xyz(ref.twist.twist.linear, inv.apply(goal[7:10]))
        put_xyz(ref.twist.twist.angular, inv.apply(goal[10:13]))
        expected = np.r_[numeric(actuator, [f"target{i}" for i in range(4)]),
                         numeric(state, [f"command{i}" for i in range(5)])]
        frames.append((odom, ref, expected))
    assert len(frames) == steps
    return initial, frames


def synthetic_calibration(manifest, initial):
    servos = [{"joint": row["joint"], "px4_index": 3 - i,
               "points": [[row["lower"], 1.], [0., 0.15], [row["upper"], -1.]]}
              for i, row in enumerate(manifest["servos"])]
    motors = [{"joint": row["joint"], "px4_index": 4 - i,
               "points": ([[-85., -1.]] if row["bidirectional"] else []) + [[0., 0.], [85., 1.]]}
              for i, row in enumerate(manifest["rotors"])]
    return {"initial_issued_command": initial, "channels": servos + motors}


class TestTopics:
    def __init__(self, node):
        self.node = node
        self.odom = node.create_publisher(VehicleOdometry, PREFIX + "/test_odometry", 1)
        self.ref = node.create_publisher(Odometry, PREFIX + "/reference", 1)
        self.status = node.create_publisher(VehicleStatus, PREFIX + "/test_status", 1)
        self.messages = {name: [] for name in ("commands", "motors", "servos", "mode")}
        for name, endpoint, kind in (("commands", "/commands", Float64MultiArray),
                                     ("motors", "/px4/actuator_motors", ActuatorMotors),
                                     ("servos", "/px4/actuator_servos", ActuatorServos),
                                     ("mode", "/px4/offboard_control_mode", OffboardControlMode)):
            node.create_subscription(kind, PREFIX + endpoint, self.messages[name].append, qos_profile_sensor_data)

    def spin_to(self, deadline):
        while (wait := deadline - time.monotonic()) > 0.:
            rclpy.spin_once(self.node, timeout_sec=wait)

    def send(self, frames, status=None):
        start = time.monotonic() + .04
        stamp = time.time_ns() + 40_000_000
        self.spin_to(start - .018)
        if status is not None:
            status.timestamp = time.time_ns() // 1000
            self.status.publish(status)
        for i, (odom, ref, _) in enumerate(frames):
            offset = i * .01
            epoch = stamp + i * 10_000_000
            self.spin_to(start + offset)
            odom.timestamp = odom.timestamp_sample = epoch // 1000
            self.odom.publish(odom)
            if status is not None and i and i % 10 == 0:
                status.timestamp = epoch // 1000
                self.status.publish(status)
            self.spin_to(start + offset + .003)
            ref.header.stamp.sec, ref.header.stamp.nanosec = divmod(epoch, 1_000_000_000)
            self.ref.publish(ref)
        self.spin_to(start + len(frames) * .01 + .05)


def compare_commands(received, frames):
    assert len(received) == len(frames), f"Received {len(received)} commands for {len(frames)} references"
    error = np.abs(np.asarray([x.data for x in received]) - np.asarray([row[2] for row in frames]))
    assert error[:, :4].max() < 1e-5 and error[:, 4:].max() < 2e-4, error.max(axis=0)
    return {"frames": len(frames), "max_servo_error_rad": error[:, :4].max(),
            "max_motor_error_N": error[:, 4:].max()}


def compare_packets(messages, frames, calibration):
    assert len(messages["motors"]) == len(frames) and len(messages["servos"]) == (len(frames) + 1) // 2
    assert all(m.direct_actuator for m in messages["mode"])
    for packet, (_, _, command) in zip(messages["motors"], frames, strict=True):
        assert packet.reversible_flags == 1 and packet.timestamp_sample <= packet.timestamp
        assert np.isnan(packet.control[5:]).all()
        for i, channel in enumerate(calibration["channels"][4:]):
            assert abs(packet.control[channel["px4_index"]] - command[4+i] / 85.) < 3e-6
    for packet, (_, _, command) in zip(messages["servos"], frames[::2], strict=True):
        assert np.isnan(packet.control[4:]).all()
        for i, channel in enumerate(calibration["channels"][:4]):
            angle, normalized = np.asarray(channel["points"]).T
            assert abs(packet.control[channel["px4_index"]] - np.interp(command[i], angle, normalized)) < 5e-6


def verify(args, manifest, calibration_path=None):
    calibrated = calibration_path is not None
    initial, frames = replay(args.gazebo_run, manifest, "triple_a11", 200, body_velocity=calibrated)
    node = rclpy.create_node("pwm_verify_client")
    topics = TestTopics(node)
    options = ["-r", "__node:=pwm_verify_bridge",
               "-r", px4_remap("vehicle_odometry", VehicleOdometry, "test_odometry"),
               "-r", px4_remap("vehicle_status", VehicleStatus, "test_status"), "-p", f"model:={args.model}",
               "-p", f"manifest:={args.manifest}"]
    if calibrated:
        options += ["-p", f"calibration:={calibration_path}"]
    else:
        options += ["-p", f"shadow_initial_command:={json.dumps(initial)}"]
    bridge = subprocess.Popen([str(args.bridge), "--ros-args", *options])
    try:
        deadline = time.monotonic() + 6.
        while topics.ref.get_subscription_count() == 0 or topics.odom.get_subscription_count() == 0:
            assert time.monotonic() < deadline and bridge.poll() is None, "Bridge discovery failed"
            rclpy.spin_once(node, timeout_sec=.05)
        topics.spin_to(time.monotonic() + .25)
        if not calibrated:
            topics.send(frames)
            assert not any(topics.messages[name] for name in ("motors", "servos", "mode"))
            return compare_commands(topics.messages["commands"], frames)

        armed = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                              nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        topics.send(frames[:20], VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_DISARMED))
        assert topics.messages["mode"] and not topics.messages["motors"] and not topics.messages["servos"]
        for messages in topics.messages.values():
            messages.clear()
        topics.send(frames, armed)
        result = compare_commands(topics.messages["commands"], frames)
        compare_packets(topics.messages, frames, json.loads(calibration_path.read_text()))
        result.update({name: len(topics.messages[name]) for name in ("motors", "servos")})
        for messages in topics.messages.values():
            messages.clear()
        topics.send(frames[:20], armed)
        assert not any(topics.messages[name] for name in ("motors", "servos", "mode")), "Actuator output resumed after a stale reference"
        result["stale_reference_latched"] = True
        return result
    finally:
        bridge.terminate()
        bridge.wait(timeout=5.)
        node.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bridge", "gazebo-run", "model", "manifest"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    rclpy.init(args=[])
    try:
        manifest = json.loads(args.manifest.read_text())
        initial, _ = replay(args.gazebo_run, manifest, "triple_a11", 1)
        with tempfile.TemporaryDirectory(prefix="hnuter-map-") as directory:
            calibration = Path(directory) / "test_only.json"
            calibration.write_text(json.dumps(synthetic_calibration(manifest, initial)))
            print(json.dumps({"shadow": verify(args, manifest),
                              "px4_packets": verify(args, manifest, calibration)}, indent=2))
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
