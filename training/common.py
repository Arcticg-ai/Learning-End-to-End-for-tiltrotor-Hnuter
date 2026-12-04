"""Shared helpers for the structured actor, training corpus, and ONNX export."""
from pathlib import Path
import hashlib
import json

import numpy as np
import onnx
import onnxruntime
import torch

RUNTIME=Path(__file__).resolve().parents[1]/"sim"

def read_json(path):
    return json.loads(path.read_text())

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def matvec(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)

def quaternion_matrix(q):
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1. - 2. * (y*y + z*z), 2. * (x*y - w*z), 2. * (x*z + w*y),
                        2. * (x*y + w*z), 1. - 2. * (x*x + z*z), 2. * (y*z - w*x),
                        2. * (x*z - w*y), 2. * (y*z + w*x), 1. - 2. * (x*x + y*y)), dim=-1).reshape(-1, 3, 3)

def atomic_checkpoint(path, state):
    staged = path.with_suffix(".tmp")
    torch.save(state, staged)
    staged.replace(path)

def load(paths):
    names=("raw","target","mask","case","family","wrench","time")
    data=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            data.append({k:f[k] for k in names})
    if not data:
        raise ValueError("No qualified causal teacher capture")
    return {k:np.concatenate([v[k] for v in data]) for k in names}

def export(actor, output, checkpoint, sample):
    args=torch.zeros(1,103)
    args[:,93]=1.
    tmp=output.with_name("actor_staged.onnx")
    torch.onnx.export(actor.eval(),args,str(tmp),input_names=["observations"],output_names=["actions"],
                      dynamic_axes={"observations":{0:"batch"},"actions":{0:"batch"}},dynamo=False,opset_version=17)
    model=onnx.load(tmp)
    onnx.helper.set_model_props(model,{"observation_interface":"hnuter_isaac_precision_reference_accel_v2",
                                      "reference_acceleration":"reference_body_velocity_difference_100hz_v1",
                                      "actor_checkpoint_sha256":sha(checkpoint)})
    onnx.checker.check_model(model)
    onnx.save(model,tmp)
    session=onnxruntime.InferenceSession(str(tmp),providers=["CPUExecutionProvider"])
    raw=sample[torch.linspace(0,len(sample)-1,48).long()].contiguous()
    with torch.no_grad():
        expected=actor(raw).numpy()
    observed=session.run(None,{"observations":raw.numpy()})[0]
    np.testing.assert_allclose(expected,observed,atol=4.e-5,rtol=2.e-5)
    tmp.replace(output)
