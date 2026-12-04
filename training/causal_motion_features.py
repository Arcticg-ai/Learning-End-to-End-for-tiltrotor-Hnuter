"""Causal demanded wrench computed from observation fields available to the direct actor."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import read_json, write_json
from common import matvec, quaternion_matrix
from common import RUNTIME


def rotation_error(matrix):
    skew=.5*torch.stack((matrix[:,2,1]-matrix[:,1,2],matrix[:,0,2]-matrix[:,2,0],
                         matrix[:,1,0]-matrix[:,0,1]),dim=1)
    sin=skew.norm(dim=1,keepdim=True)
    cos=.5*(matrix.diagonal(dim1=1,dim2=2).sum(dim=1,keepdim=True)-1.)
    angle=torch.atan2(sin,cos)
    return skew*torch.where(sin>1.e-5, angle/sin.clamp_min(1.e-5), torch.ones_like(sin))


class CausalWrenchFeatures(nn.Module):
    def __init__(self, policy, center):
        super().__init__()
        parameters={"gain":policy["weights"],"scale":policy["wrench_scale"],
                    "inertia":policy["inertia_diagonal"],"com":center,
                    "mass":policy["mass_kg"],"acceleration_factor":policy["acceleration_factor"]}
        for name,v in parameters.items():
            self.register_buffer(name,torch.as_tensor(v,dtype=torch.float32))

    def forward(self, raw):
        row0,row1=raw[:,7:10],raw[:,10:13]
        actual=torch.stack((row0,row1,torch.linalg.cross(row0,row1)),dim=1)
        inverse=actual.transpose(1,2)
        reference=quaternion_matrix(raw[:,93:97])
        relative=inverse@reference
        omega=matvec(inverse,raw[:,100:103])
        com=matvec(relative,self.com.expand_as(omega))
        ref_velocity=matvec(inverse,raw[:,97:100])+torch.linalg.cross(omega,com)
        up=inverse[:,:,2]
        inputs=torch.cat((raw[:,:3],ref_velocity-raw[:,28:31],rotation_error(relative),
                          omega-5.*raw[:,31:34],up,ref_velocity,omega),dim=1)
        mass_force=(inputs@self.gain.T).clamp(-1.,1.)*self.scale
        linear=matvec(relative,raw[:,74:77])
        angular=matvec(relative,raw[:,77:80])
        com_acc=linear+torch.linalg.cross(angular,com)+torch.linalg.cross(omega,torch.linalg.cross(omega,com))
        twist=angular*self.inertia+torch.linalg.cross(omega,omega*self.inertia)
        return mass_force+self.acceleration_factor*torch.cat((self.mass*com_acc,twist),dim=1)


if __name__=="__main__":
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("policy","data","output"):
        ap.add_argument("--"+k,required=True,type=Path)
    args=ap.parse_args()
    compiler=CausalWrenchFeatures(read_json(args.policy),read_json(RUNTIME/"model_manifest.json")["base_link_com_urdf_m"])
    errors=[]
    sample_count=0
    with torch.no_grad():
        for path in sorted(args.data.rglob("teacher.npz")):
            with np.load(path,allow_pickle=False) as f:
                raw=torch.from_numpy(f["raw"])
                expected=torch.from_numpy(f["wrench"])
                predicted=compiler(raw)
                errors.append((predicted-expected).numpy())
                sample_count+=len(raw)
    d=np.concatenate(errors)
    stats={"samples":sample_count,"median_abs":np.median(abs(d),axis=0).tolist(),
           "p95_abs":np.quantile(abs(d),.95,axis=0).tolist(),"rmse":np.sqrt(np.mean(d*d,axis=0)).tolist()}
    write_json(args.output,stats)
    print(stats)
