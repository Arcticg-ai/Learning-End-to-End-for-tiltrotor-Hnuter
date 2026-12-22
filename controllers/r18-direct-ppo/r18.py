#!/usr/bin/env python3
"""R18 model verification, local replay and standard input shadow inference."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
POLICIES = json.loads((HERE / "original/policies.json").read_text())
BUNDLE = "Hnuter-N150-Offboard-Seed161-Ubuntu24-amd64"
ARCHIVE_HASH = "33f0dfe5867a9e501cdfcee78bc5897639ff2c3c1afa2e40345d0eb08144189e"
LIB_HASH = "a5faaf78a37590d3fe640f887620e74f6022d34550172b91ad2131bf0ad77d64"


def check_hash(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")


def verify():
    for row in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = row.split("  ", 1)
        check_hash((HERE / name).read_bytes(), digest, name)
    for name, spec in POLICIES.items():
        check_hash(gzip.decompress((HERE / spec["file"]).read_bytes()), spec["onnx_sha256"], name)


def runtime(folder, custom):
    env = os.environ.copy()
    if custom:
        return str(custom.resolve(strict=True)), env
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        raise ValueError("Build for this architecture, then pass --binary with the local executable.")
    # Use only the ONNX Runtime library. No Seed 161 executable or PX4 node is started.
    lib = HERE / "lib/libonnxruntime.so.1"
    if lib.is_file():
        raw = lib.read_bytes()
    else:
        archive = HERE.parents[1] / "deploy/n150_offboard/artifacts" / (BUNDLE + ".tar.gz")
        check_hash(archive.read_bytes(), ARCHIVE_HASH, archive.name)
        with tarfile.open(archive, "r:gz") as tar:
            with tar.extractfile(BUNDLE + "/lib/libonnxruntime.so.1.20.1") as handle:
                raw = handle.read()
    check_hash(raw, LIB_HASH, "ONNX Runtime 1.20.1")
    (folder / "libonnxruntime.so.1").write_bytes(raw)
    env["LD_LIBRARY_PATH"] = str(folder)
    return str(HERE / "bin/r18-shadow-amd64"), env


def replay(binary, env, path, key):
    data = gzip.decompress((HERE / "tests" / (key + ".csv.gz")).read_bytes())
    print(key, flush=True)
    subprocess.run([binary, str(path), "--check"], input=data, env=env, check=True)
    # Verify the public stream interface independently of the built-in comparison.
    reference = [row.split(b",") for row in data.splitlines()]
    raw = b"".join(b",".join(row[:29]) + b"\n" for row in reference)
    proc = subprocess.run([binary, str(path), "--stream"], input=raw,
                          env=env, capture_output=True, check=True)
    result = proc.stdout.splitlines()[1:]
    if len(result) != len(reference):
        raise ValueError("Truncated shadow output")
    for src, dst in zip(reference, result):
        observed = [float(x) for x in dst.split(b",")]
        if len(observed) != 10 or not all(math.isfinite(x) for x in observed):
            raise ValueError("Bad shadow output")
        if abs(observed[0] - float(src[0])) > 1e-7 or any(
            abs(v - float(w)) > .00003 for v, w in zip(observed[1:5], src[-4:])
        ):
            raise ValueError("Timestamp or joint command mismatch")
    sample = raw.splitlines()[0]
    for bad in (sample + b"\n" + sample, b"0,1", sample.replace(b",0,", b",nan,", 1)):
        failure = subprocess.run([binary, str(path), "--stream"], input=bad, env=env,
                                 capture_output=True)
        if failure.returncode != 1:
            raise ValueError("Invalid input was not rejected cleanly")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["verify", "self-test", "stream", "example"])
    p.add_argument("--model", choices=list(POLICIES), help="Default: seed162-update200, or all in self-test")
    p.add_argument("--binary", type=Path, help="Use your own CMake build of r18-shadow")
    opts = p.parse_args()
    verify()
    if opts.mode == "verify":
        print("OK: 4 R18 actors and controller files")
        return
    keys = [opts.model or "seed162-update200"]
    if opts.mode == "self-test" and not opts.model:
        keys = list(POLICIES)
    if opts.mode == "example":
        with gzip.open(HERE / "tests" / (keys[0] + ".csv.gz"), "rt") as f:
            for line in f:
                print(",".join(line.split(",")[:29]))
        return
    with tempfile.TemporaryDirectory(prefix="r18-") as td:
        folder = Path(td)
        binary, env = runtime(folder, opts.binary)
        for key in keys:
            print(f"R18 {key}   CPU   observation=84   action=9", file=sys.stderr)
            path = folder / "actor.onnx"
            path.write_bytes(gzip.decompress((HERE / POLICIES[key]["file"]).read_bytes()))
            if opts.mode == "self-test":
                replay(binary, env, path, key)
            else:
                subprocess.run([binary, str(path), "--stream"], check=True, env=env)
    if opts.mode == "self-test":
        print(f"PASS: {len(keys)} controller(s), {len(keys)*359} frames, no actuator transport")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, tarfile.TarError, subprocess.CalledProcessError) as e:
        sys.exit(f"R18: {e}")
