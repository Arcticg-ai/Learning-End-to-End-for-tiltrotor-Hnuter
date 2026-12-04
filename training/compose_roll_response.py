"""Combine the nominal and high-roll inverse responses in the direct actor."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from causal_motion_features import CausalWrenchFeatures
from common import export
from distill_wrench_response import ActuatorGeometry, ResponseActor, RUNTIME
from common import matvec, quaternion_matrix
from common import read_json, sha
from common import atomic_checkpoint


class RollResponse(ResponseActor):
    def __init__(self, features, geometry, scale, rotor_boundary_response=False, refinement_weight=.65):
        super().__init__(features, geometry, scale)
        self.rotor_boundary_response = rotor_boundary_response
        self.refinement_weight = refinement_weight
        self.roll_response = nn.Sequential(nn.Linear(12, 128), nn.SiLU(), nn.Linear(128, 128),
                                           nn.SiLU(), nn.Linear(128, 54))

    @staticmethod
    def roll_weight(raw):
        ref = quaternion_matrix(raw[:, 93:97])[:, 2]
        # Select high tilt with the longitudinal axis near the horizontal plane.
        # The gate is invariant to world yaw and uses only the live reference.
        tilt = ((.99 - ref[:, 2:3]) / .12).clamp(0., 1.)
        alignment = ((.22 - ref[:, :1].abs()) / .13).clamp(0., 1.)
        weight = tilt * alignment
        return weight.square() * (3. - 2. * weight)

    def correction(self, signal, error, weight):
        nominal = self.response(signal)
        roll = self.roll_response(signal)
        gain = (nominal + weight * (roll - nominal)).reshape(-1, 9, 6)
        delta = matvec(gain, error) * self.geometry.change_scale
        return delta.clamp(-self.geometry.step, self.geometry.step)

    def forward(self, raw):
        baseline, gravity, signal, error = self.prepare(raw)
        weight = self.roll_weight(raw)
        delta = self.correction(signal, error, weight)
        change = (baseline + delta).clamp(self.geometry.lo, self.geometry.hi)
        actual = raw[:, 3:7] + self.geometry.offset[:4]
        margin = torch.minimum(actual - self.geometry.lo[:4], self.geometry.hi[:4] - actual)
        near = ((.18 - margin.amin(1, keepdim=True)) / .14).clamp(0., 1.)
        if self.rotor_boundary_response:
            thrust = change[:, 4:]
            thrust_margin = torch.minimum(thrust - self.geometry.lo[4:], self.geometry.hi[4:] - thrust)
            rotor_near = ((1.2 - thrust_margin.amin(1, keepdim=True)) / 1.2).clamp(0., 1.)
            adjustment = self.refinement_weight * torch.maximum(near * weight, rotor_near)
        else:
            adjustment = self.refinement_weight * near * weight
        remaining, _ = self.geometry(change, gravity)
        refinement = (self.features(raw) - remaining) / self.wrench_scale
        second = self.correction(self.signal(change, gravity), refinement, weight)
        total = (change + adjustment * second - baseline).clamp(-self.geometry.step, self.geometry.step)
        change = (baseline + total).clamp(self.geometry.lo, self.geometry.hi)
        _, holding = self.geometry(change, gravity)
        command = torch.cat((change[:, :4] + holding / self.geometry.kp, change[:, 4:]), dim=1)
        return (command - self.geometry.offset) / self.geometry.unit


def compose(args):
    model = read_json(RUNTIME / "model_manifest.json")
    servo = read_json(RUNTIME / "protocol/actuator_contract.json")["servos"]
    config = read_json(args.policy)
    geometry = ActuatorGeometry(read_json(args.geometry), model, servo)
    actor = RollResponse(CausalWrenchFeatures(config, model["base_link_com_urdf_m"]), geometry,
                         config["wrench_scale"], args.rotor_boundary_response, args.refinement_weight)
    base = torch.load(args.nominal, weights_only=True, map_location="cpu")["model"]
    roll = torch.load(args.roll, weights_only=True, map_location="cpu")["model"]
    weights = {k: v for k, v in base.items() if k not in ("geometry.lo", "geometry.hi")}
    weights.update({"roll_response." + k.removeprefix("response."): v
                    for k, v in roll.items() if k.startswith("response.")})
    missing = actor.load_state_dict(weights, strict=False)
    if set(missing.missing_keys) != {"geometry.lo", "geometry.hi"} or missing.unexpected_keys:
        raise ValueError(f"Incompatible response heads: {missing}")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "actor.pt"
    atomic_checkpoint(checkpoint, {"format": "hnuter_posture_conditioned_response_v1", "model": actor.state_dict(),
                                   "rotor_boundary_response": args.rotor_boundary_response,
                                   "refinement_weight": args.refinement_weight,
                                   "nominal_sha256": sha(args.nominal), "roll_sha256": sha(args.roll)})
    with np.load(next(args.corpus.rglob("teacher.npz")), allow_pickle=False) as sample:
        export(actor, args.output / "actor.onnx", checkpoint, torch.from_numpy(sample["raw"].copy()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("nominal", "roll", "policy", "geometry", "corpus", "output"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--rotor-boundary-response", action="store_true")
    parser.add_argument("--refinement-weight", type=float, default=.65)
    compose(parser.parse_args())
