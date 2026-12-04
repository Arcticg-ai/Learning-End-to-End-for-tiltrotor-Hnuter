#!/usr/bin/env bash
set -eo pipefail

if [[ $# -ne 6 ]]; then
    printf '%s\n' 'Usage: bash package.sh OUTPUT_DIRECTORY GAZEBO_RUN REPORT_DIRECTORY PX4_MSGS_WORKSPACE ONNXRUNTIME_ROOT AGENT_PREFIX' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$here/../.." && pwd -P)
output=$(realpath -m -- "$1")
replay=$(realpath -e -- "$2")
reports=$(realpath -e -- "$3")
px4_ws=$(realpath -e -- "$4")
ort=$(realpath -e -- "$5")
agent=$(realpath -e -- "$6")
release=Hnuter-N150-Offboard-Seed161-Ubuntu24-amd64

if [[ $(uname -m) != x86_64 ]] || ! grep -q '^VERSION_ID="24.04"$' /etc/os-release; then
    printf '%s\n' 'Build this binary release on Ubuntu 24.04 x86_64.' >&2
    exit 1
fi
if [[ -e "$output/$release.tar.gz" ]]; then
    printf '%s\n' 'The requested release archive already exists.' >&2
    exit 1
fi
source /opt/ros/jazzy/setup.bash
source "$px4_ws/install/setup.bash"
set -u

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
bundle="$work/$release"
mkdir -p "$bundle"/{agent/lib,bin,config,licenses,model,tests/replay,validation} "$output"

cmake -S "$repo/deploy/px4_ros2" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
    -DONNXRUNTIME_ROOT="$ort" -DCMAKE_SKIP_INSTALL_RPATH=ON \
    '-DCMAKE_CXX_FLAGS=-march=x86-64 -mtune=generic'
cmake --build "$work/build" --parallel 2
cmake --install "$work/build" --prefix "$work/install"
install -m755 "$work/install/lib/hnuter_pwm_bridge/pwm_bridge" "$bundle/bin/"
install -m755 "$here/hnuter" "$here/run-agent" "$bundle/"
install -m644 "$here/README.md" "$here/ros-env.bash" "$bundle/"
install -m644 "$here/calibration.template.json" "$bundle/config/"
install -m644 "$repo/deploy/px4_ros2/verify_ros2.py" "$bundle/tests/"

gzip -dc -- "$repo/models/seed161.onnx.gz" > "$bundle/model/seed161.onnx"
model_hash=8cb7bb8fea874eccbc5f2aca59f5e000bb5607c075bd8797839143ffb7968fd6
(cd -- "$bundle/model" && printf '%s  seed161.onnx\n' "$model_hash" | sha256sum --check --quiet)
install -m644 "$repo/sim/model_manifest.json" "$bundle/model/"
install -m644 "$repo/sim/protocol/actuator_contract.json" "$repo/sim/protocol/feetech_pwm_stress.json" "$bundle/config/"
for name in official_acceptance hold90_acceptance ros2_replay_verification firmware_dds_verification; do
    install -m644 "$reports/$name.json" "$bundle/validation/"
done

px4_msgs=$(ros2 pkg prefix px4_msgs)
if [[ $(realpath -- "$px4_msgs") != "$px4_ws/install" && $(realpath -- "$px4_msgs") != "$px4_ws/install/px4_msgs" ]]; then
    printf '%s\n' 'The active px4_msgs prefix must come from the requested PX4 workspace.' >&2
    exit 1
fi
mkdir -p "$bundle/lib/python3.12/site-packages" "$bundle/share/px4_msgs"
install -m644 "$px4_msgs"/lib/libpx4_msgs*.so "$bundle/lib/"
cp -rL "$px4_msgs/lib/python3.12/site-packages/px4_msgs" "$bundle/lib/python3.12/site-packages/"
find "$bundle/lib/python3.12/site-packages" -type d -name __pycache__ -exec rm -rf -- {} +
cp -rL "$px4_msgs/share/px4_msgs"/{msg,srv,package.xml} "$bundle/share/px4_msgs/"
for index in packages rosidl_interfaces; do
    install -Dm644 "$px4_msgs/share/ament_index/resource_index/$index/px4_msgs" \
        "$bundle/share/ament_index/resource_index/$index/px4_msgs"
done
install -m644 "$px4_ws/src/px4_msgs/LICENSE" "$bundle/licenses/px4_msgs.LICENSE"

install -m644 "$ort/lib/libonnxruntime.so.1.20.1" "$ort/lib/libonnxruntime_providers_shared.so" "$bundle/lib/"
ln -s libonnxruntime.so.1.20.1 "$bundle/lib/libonnxruntime.so.1"
install -m644 "$ort/LICENSE" "$bundle/licenses/onnxruntime.LICENSE"
install -m644 "$ort/ThirdPartyNotices.txt" "$bundle/licenses/onnxruntime.ThirdPartyNotices.txt"

install -m755 "$agent/bin/MicroXRCEAgent" "$bundle/agent/"
for lib in libmicroxrcedds_agent.so.2.4 libmicroxrcedds_client.so.2.4 libmicrocdr.so.2.0 libfastrtps.so.2.14.6 libfastcdr.so.2.2.7; do
    install -m644 "$agent/lib/$lib" "$bundle/agent/lib/"
done
for component in microxrcedds_agent fastrtps fastcdr; do
    install -m644 "$agent/share/$component/LICENSE" "$bundle/licenses/$component.LICENSE"
done
printf '%s\n' 'The bundled Micro-XRCE-DDS Client 2.4.3 and Micro CDR 2.0.1 use Apache-2.0. See microxrcedds_agent.LICENSE for the license text.' \
    > "$bundle/licenses/agent-dependencies.txt"

px4_revision=$(git -C "$px4_ws/src/px4_msgs" rev-parse HEAD)
/usr/bin/python3 - "$replay" "$bundle" "$model_hash" "$px4_revision" <<'PY'
import csv
import itertools
import json
from pathlib import Path
import sys

replay, bundle = map(Path, sys.argv[1:3])
dest = bundle / "tests/replay"
case = "triple_a11"
plan = next(row for row in json.loads((replay / "plan.json").read_text()) if row["name"] == case)
(dest / "plan.json").write_text(json.dumps([{"name": case, "command": plan["command"][:1],
                                           "trim": plan["trim"][:1]}]) + "\n")
for name, count, keys in (
    ("samples.csv", 200, ["x", "y", "z", "qx", "qy", "qz", "qw"] + [f"command{i}" for i in range(5)]),
    ("actuators.csv", 800, [f"target{i}" for i in range(4)]),
    ("reference_inputs.csv", 200, ["vx", "vy", "vz", "wx", "wy", "wz"] + [f"obs{i}" for i in range(90, 103)]),
):
    with (replay / name).open(newline="") as source, (dest / name).open("w", newline="") as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=["case", "t", *keys], extrasaction="ignore")
        writer.writeheader()
        rows = list(itertools.islice((row for row in reader if row["case"] == case), count))
        if len(rows) != count:
            raise RuntimeError(f"Incomplete replay data in {name}")
        writer.writerows(rows)

(bundle / "RELEASE.json").write_text(json.dumps({
    "platform": "Ubuntu 24.04 x86_64",
    "ros": "Jazzy",
    "runtime": "ONNX Runtime 1.20.1 CPU",
    "model": "Seed 161",
    "model_sha256": sys.argv[3],
    "px4_msgs_commit": sys.argv[4],
    "agent": "Micro-XRCE-DDS-Agent 2.4.3",
    "default_mode": "shadow",
    "acceptance": "bench only: compound44 fails the 90 s loaded Gazebo hold",
}, indent=2) + "\n")
PY

(cd -- "$bundle" && find . \( -type f -o -type l \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$work/SHA256SUMS")
install -m644 "$work/SHA256SUMS" "$bundle/"
tar -C "$work" -czf "$work/$release.tar.gz" "$release"
install -m644 "$work/$release.tar.gz" "$output/"
(cd -- "$output" && sha256sum "$release.tar.gz" > "$release.tar.gz.sha256")
printf '%s\n' "$output/$release.tar.gz"
