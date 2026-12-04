"""Learn the allocator's local response with an exact zero wrench-error fixed point."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import read_json, write_json
from causal_motion_features import CausalWrenchFeatures
from common import export, load
from common import matvec, quaternion_matrix
from common import RUNTIME
from common import atomic_checkpoint


class ActuatorGeometry(nn.Module):
    def __init__(self, description, manifest, servo):
        super().__init__()
        self.frames=[]
        q=quaternion_matrix(torch.tensor([l["quat"] for l in description["links"]]))
        self.register_buffer("rotations",q)
        for l in description["links"]:
            self.frames.append((l["parent"],l["servo"]))
        self.servos=[next(i for i,(_,servo_id) in enumerate(self.frames) if servo_id==j) for j in range(4)]
        values={}
        for k,key in (("pos","position"),("axes","axis"),("com","com"),("mass","mass")):
            values[k]=torch.tensor([l[key] for l in description["links"]],dtype=torch.float32)
        values["descendants"]=torch.tensor([[bool(l["servo_mask"]&(1<<i)) for l in description["links"]]
                                             for i in range(4)],dtype=torch.float32)
        values["rotor_id"]=torch.tensor([l["link"] for l in description["rotors"]],dtype=torch.long)
        values["rotor_direction"]=torch.tensor([l["axis"] for l in description["rotors"]],dtype=torch.float32)
        values["rotor_reaction"]=torch.tensor([l["reaction"] for l in description["rotors"]],dtype=torch.float32)
        values["kp"]=torch.tensor([s["kp"] for s in servo],dtype=torch.float32)
        values["offset"]=torch.tensor(manifest["hover_trim_servos_rad"]+manifest["hover_trim_thrusts_N"])
        values["unit"]=torch.tensor([.25]*4+[.50]*5)
        values["step"]=torch.tensor([.055]*4+[.8]*5)
        values["change_scale"]=torch.tensor([.15]*4+[3.]*5)
        rotors=manifest["rotors"]
        trim=manifest["hover_trim_thrusts_N"]
        rotor_lower=[max(t-50.,-r["max_thrust_N"] if r["bidirectional"] else 0.) for r,t in zip(rotors,trim)]
        rotor_upper=[min(t+50.,r["max_thrust_N"]) for r,t in zip(rotors,trim)]
        values["lo"]=torch.tensor([s["lower"] for s in servo]+rotor_lower)
        values["hi"]=torch.tensor([s["upper"] for s in servo]+rotor_upper)
        for k,v in values.items():
            self.register_buffer(k,v)

    def forward(self, action, gravity):
        q,thrust=action[:,:4],action[:,4:]
        origin,rot,center,axes=[],[],[],[]
        zero=q[:, :1]*0.
        one=zero+1.
        for i,(parent,servo) in enumerate(self.frames):
            if parent<0:
                absolute=torch.eye(3,device=q.device).expand(q.shape[0],-1,-1)*one[:,None,:]
                p=torch.zeros((1,3),device=q.device)*one
            else:
                absolute=rot[parent]@self.rotations[i]
                p=origin[parent]+matvec(rot[parent],self.pos[i].expand(q.shape[0],3))
            axes.append(matvec(absolute,self.axes[i].expand(q.shape[0],3)))
            if servo>=0:
                axis=self.axes[i]
                angle=q[:,servo:servo+1]
                quat=torch.cat((torch.cos(.5*angle),torch.sin(.5*angle)*axis[None]),dim=1)
                absolute=absolute@quaternion_matrix(quat)
            origin.append(p);rot.append(absolute)
            center.append(p+matvec(absolute,self.com[i].expand(q.shape[0],3)))
        origins=torch.stack(origin,dim=1)
        centers=torch.stack(center,dim=1)
        rotation=torch.stack(rot,dim=1)
        total_com=(centers*self.mass[None,:,None]).sum(1)/self.mass.sum()
        rotor_center=centers[:,self.rotor_id]
        force=matvec(rotation[:,self.rotor_id],self.rotor_direction[None]*thrust[...,None])
        prop_torque=force*self.rotor_reaction[None,:,None]
        about_com=torch.linalg.cross(rotor_center-total_com[:,None],force)+prop_torque
        base_wrench=torch.cat((force.sum(1),about_com.sum(1)),dim=1)
        pivot=origins[:,self.servos,None,:]
        axis=torch.stack([axes[i] for i in self.servos],dim=1)
        rotor_load=torch.linalg.cross(rotor_center[:,None]-pivot,force[:,None])+prop_torque[:,None]
        weight=self.mass[None,:,None]*gravity[:,None,:]
        gravity_load=torch.linalg.cross(centers[:,None]-pivot,weight[:,None])
        holding=-((rotor_load*self.descendants[None,:,self.rotor_id,None]).sum(2)
                   +(gravity_load*self.descendants[None,:,:,None]).sum(2))
        return base_wrench,(holding*axis).sum(2)

    def unbias(self,prior,gravity):
        _,h0=self(prior,gravity)
        midpoint=torch.cat((prior[:,:4]-h0/self.kp,prior[:,4:]),dim=1)
        _,h1=self(midpoint,gravity)
        return torch.cat((prior[:,:4]-h1/self.kp,prior[:,4:]),dim=1)


class ResponseActor(nn.Module):
    def __init__(self,features,geometry,wrench_scale,bound_correction=False,periodic_gain=False):
        super().__init__()
        self.features,self.geometry=features,geometry
        self.bound_correction=bound_correction
        self.periodic_gain=periodic_gain
        self.register_buffer("wrench_scale",torch.tensor(wrench_scale))
        self.response=nn.Sequential(nn.Linear(13 if periodic_gain else 12,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,54))

    def signal(self,action,gravity):
        q=action[:,:4]
        thrust=action[:,4:]/14.
        if self.periodic_gain:
            # The wrench Jacobian depends on joint geometry and thrust. Gravity enters holding separately.
            return torch.cat((q.sin(),q.cos(),thrust),dim=1)
        return torch.cat((q,thrust,gravity/9.81),dim=1)

    def prepare(self,raw):
        actual=raw[:,7:10]
        row1=raw[:,10:13]
        gravity=-9.81*torch.linalg.cross(actual,row1)
        previous=raw[:,19:28]*self.geometry.unit+self.geometry.offset
        baseline=self.geometry.unbias(previous,gravity)
        available,_=self.geometry(baseline,gravity)
        geometry_features=self.signal(baseline,gravity)
        error=(self.features(raw)-available)/self.wrench_scale
        return baseline,gravity,geometry_features,error

    def advance(self,signal,error):
        gain=self.response(signal).reshape(-1,9,6)
        delta=matvec(gain,error)*self.geometry.change_scale
        return delta.clamp(-self.geometry.step,self.geometry.step),gain

    def forward(self,raw):
        baseline,gravity,signal,error=self.prepare(raw)
        delta,_=self.advance(signal,error)
        change=(baseline+delta).clamp(self.geometry.lo,self.geometry.hi)
        if self.bound_correction:
            actual=raw[:,3:7]+self.geometry.offset[:4]
            limit_distance=torch.minimum(actual-self.geometry.lo[:4],self.geometry.hi[:4]-actual).amin(1,keepdim=True)
            near=(.18-limit_distance).div(.14).clamp(0.,1.)
            remaining,_=self.geometry(change,gravity)
            refinement=(self.features(raw)-remaining)/self.wrench_scale
            geometry_signal=self.signal(change,gravity)
            second,_=self.advance(geometry_signal,refinement)
            total=(change+.65*near*second-baseline).clamp(-self.geometry.step,self.geometry.step)
            change=(baseline+total).clamp(self.geometry.lo,self.geometry.hi)
        _,holding=self.geometry(change,gravity)
        command=torch.cat((change[:,:4]+holding/self.geometry.kp,change[:,4:]),dim=1)
        return (command-self.geometry.offset)/self.geometry.unit


@torch.no_grad()
def prepare_samples(actor,raw,target):
    state=[]; gravity=[]; x=[]; error=[]; goal=[]
    for r,t in zip(raw.split(2048),target.split(2048)):
        a,g,f,e=actor.prepare(r)
        ideal=actor.geometry.unbias(t*actor.geometry.unit+actor.geometry.offset,g)
        state.append(a);gravity.append(g);x.append(f);error.append(e);goal.append(ideal-a)
    return tuple(torch.cat(v) for v in (state,gravity,x,error,goal))


@torch.no_grad()
def analytic_samples(actor,prior,gravity,*,with_jacobian=False):
    # Local slope labels are computed during training; they are absent from inference.
    f=actor.geometry
    step=.001*f.change_scale
    value=[]
    jacobians=[]
    for p,g in zip(prior.split(512),gravity.split(512)):
        delta=torch.diag(step)[None,:,:]
        b=len(p)
        frame=torch.cat((p[:,None,:]+delta,p[:,None,:]-delta),dim=1)
        wrench,_=f(frame.reshape(-1,9),g[:,None].expand(-1,18,-1).reshape(-1,3))
        pos,neg=wrench.reshape(b,18,6).split(9,dim=1)
        jac=((pos-neg)*500.).transpose(1,2)/actor.wrench_scale[:,None]
        factor=jac@jac.transpose(1,2)+.035**2*torch.eye(6)
        gain=torch.linalg.solve(factor,jac).transpose(1,2)
        value.append(gain)
        if with_jacobian:
            jacobians.append(jac)
    gain=torch.cat(value)
    return (gain,torch.cat(jacobians)) if with_jacobian else gain


def run(args):
    torch.manual_seed(args.seed)
    rng=torch.Generator().manual_seed(args.seed+515)
    description=read_json(args.geometry)
    manifest=read_json(RUNTIME/"model_manifest.json")
    servo=read_json(RUNTIME/"protocol/actuator_contract.json")["servos"]
    policy=read_json(args.policy)
    actor=ResponseActor(CausalWrenchFeatures(policy,manifest["base_link_com_urdf_m"]),
                        ActuatorGeometry(description,manifest,servo),policy["wrench_scale"],args.bound_correction,args.periodic_gain)
    output=args.output/f"seed_{args.seed}"/"structured_response"
    model=output/"actor.pt"
    if model.is_file() or args.weights:
        if args.weights and not model.is_file():
            original=torch.load(args.weights,weights_only=True,map_location="cpu")
            contract_bounds={key:value.clone() for key,value in actor.geometry.state_dict().items() if key in ("lo","hi")}
            actor.load_state_dict(original["model"])
            if args.refresh_physical_bounds:
                actor.geometry.lo.copy_(contract_bounds["lo"])
                actor.geometry.hi.copy_(contract_bounds["hi"])
            output.mkdir(exist_ok=True,parents=True)
            atomic_checkpoint(model,dict(original,bound_correction=args.bound_correction,model=actor.state_dict(),
                                         registered_physical_bounds=args.refresh_physical_bounds))
        loaded=torch.load(model,weights_only=True,map_location="cpu")
        actor.load_state_dict(loaded["model"])
        example=next(iter(sorted(args.data.rglob("teacher.npz"))))
        with np.load(example,allow_pickle=False) as f:
            export(actor,output/"actor.onnx",model,torch.from_numpy(f["raw"]))
        return
    paths=sorted(args.data.rglob("teacher.npz"))
    if args.feedback:
        paths+=sorted(args.feedback.rglob("teacher.npz"))
    for path in args.additional:
        paths+=sorted(path.rglob("teacher.npz"))
    pack=load(paths)
    ids=np.arange(len(pack["raw"]))
    if len(ids)>100000:
        selector=np.random.default_rng(args.seed+721)
        extreme=np.flatnonzero(np.char.startswith(pack["case"],"train_635121"))
        common=np.setdiff1d(ids,extreme,assume_unique=True)
        keep=min(24000,len(extreme))
        ids=np.sort(np.r_[selector.choice(common,100000-keep,replace=False),
                          selector.choice(extreme,keep,replace=False)])
    raw,target,mask=[torch.from_numpy(pack[k][ids]) for k in ("raw","target","mask")]
    cases=np.array([n.split("__",1)[0] for n in pack["case"][ids]])
    family=pack["family"][ids]
    held=[sorted(set(cases[family==f]))[-1] for f in sorted(set(family))]
    train=torch.from_numpy(~np.isin(cases,held))
    state,gravity,feature,error,step=prepare_samples(actor,raw.float(),target.float())
    opt=torch.optim.AdamW(actor.response.parameters(),lr=.0007,weight_decay=1.e-6)
    output.mkdir(exist_ok=True,parents=True)
    i=torch.where(train)[0]
    special=i[torch.from_numpy(np.char.startswith(cases[i.numpy()],"train_635121"))]
    ordinary=min(len(i),22000 if args.periodic_gain else 11000 if len(special) else 16000)
    rare=11000 if args.periodic_gain else 5000
    normal=i[torch.randperm(len(i),generator=rng)[:ordinary]]
    synth=torch.cat((normal,special[torch.randperm(len(special),generator=rng)[:rare]]))
    # Cover realistic local actuator changes outside one nominal trajectory manifold.
    ds=torch.tensor([.075]*4+[.28]*5)
    altered=(state[synth]+torch.randn((len(synth),9),generator=rng)*ds).clamp(actor.geometry.lo,actor.geometry.hi)
    grav=gravity[synth]
    facts=analytic_samples(actor,altered,grav,with_jacobian=args.periodic_gain)
    slope,jac=(facts if args.periodic_gain else (facts,None))
    geo=actor.signal(altered,grav)
    for k in range(1,args.updates+1):
        ix=i[torch.randint(len(i),(512,),generator=rng)]
        jx=torch.randint(len(geo),(384,),generator=rng)
        delta,_=actor.advance(feature[ix],error[ix])
        raw_loss=F.smooth_l1_loss((delta/actor.geometry.change_scale)[mask[ix]],
                                 (step[ix]/actor.geometry.change_scale)[mask[ix]],beta=.025)
        local=actor.response(geo[jx]).reshape(-1,9,6)
        derivative_loss=F.smooth_l1_loss(local,slope[jx],beta=.25)
        loss=12.*raw_loss+derivative_loss
        if args.periodic_gain:
            request=(error[synth[jx]]+.018*torch.randn((len(jx),6),generator=rng)).clamp(-.45,.45)
            candidate=matvec(local,request)*actor.geometry.change_scale
            feasible=(altered[jx]+candidate.clamp(-actor.geometry.step,actor.geometry.step)).clamp(
                actor.geometry.lo,actor.geometry.hi)-altered[jx]
            change=matvec(jac[jx],feasible/actor.geometry.change_scale)
            residual=request-change
            response_loss=F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.045)
            loss=loss+8.*response_loss
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.response.parameters(),4.,error_if_nonfinite=True)
        opt.step()
        if k==1 or k%300==0 or k==args.updates:
            with torch.no_grad():
                sample=torch.where(~train)[0][::max(1,int((~train).sum())//2048)]
                output_error=actor(raw[sample])-target[sample]
                qerr=float(torch.rad2deg(.25*output_error[:,:4][mask[sample,:4]].square().mean().sqrt()))
                terr=float(.5*output_error[:,4:].square().mean().sqrt())
            x={"update":k,"delta_loss":float(raw_loss.detach()),"inverse_slope_loss":float(derivative_loss.detach()),
               "held_tilt_rmse_deg":qerr,"held_motor_rmse_n":terr,"held_geometry":held}
            write_json(output/"progress.json",x);print(x,flush=True)
    atomic_checkpoint(model,{"format":"hnuter_structured_direct_response_v1","model":actor.state_dict(),
                             "bound_correction":args.bound_correction,"periodic_gain":args.periodic_gain})
    export(actor,output/"actor.onnx",model,raw[~train])


if __name__=="__main__":
    torch.set_num_threads(2)
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("data","policy","geometry","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--feedback",type=Path)
    ap.add_argument("--additional",type=Path,nargs="*",default=[])
    ap.add_argument("--bound-correction",action="store_true")
    ap.add_argument("--weights",type=Path)
    ap.add_argument("--refresh-physical-bounds",action="store_true")
    ap.add_argument("--periodic-gain",action="store_true")
    ap.add_argument("--seed",type=int,default=161)
    ap.add_argument("--updates",type=int,default=1800)
    run(ap.parse_args())
