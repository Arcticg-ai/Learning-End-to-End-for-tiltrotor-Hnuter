from study import *
import torch, numpy as np
from torch import nn
from joint_ab.policy import DirectFeedback
from nonlinear_split import Nonlinear
from verify_split_c0 import ActuatorGeometry,spec,manifest,F
from policy import apply_target, ppo_ratio, examples
from common import export

def construct(branch,seed):
    # Only mechanical constants and the identical forward graph are shared with C.
    assert branch in ('B','C')
    torch.manual_seed(seed)
    g=ActuatorGeometry(read(F/'geometry.json'),manifest,read(F/'gazebo_contract.json')['servos'])
    net=DirectFeedback(Nonlinear(),g,spec['wrench_scale'])
    if branch=='B':
        d=torch.load(A/'checkpoint.pt',weights_only=True,map_location='cpu')
        net.load_state_dict(d['actor'],strict=True)
    assert sum(p.numel() for p in net.parameters())==54844
    assert all(p.requires_grad for p in net.parameters())
    return net

@torch.no_grad()
def save_actor(net,d,x):
    import onnx,onnxruntime as ort
    d.mkdir(exist_ok=True,parents=True)
    ck=d/'model.pt'
    tmp=d/'model.tmp'
    torch.save(dict(actor=net.state_dict()),tmp);tmp.replace(ck)
    f=d/'actor.onnx'
    export(net.eval(),f,ck,x)
    a=onnx.load(f)
    onnx.helper.set_model_props(a,{**{v.key:v.value for v in a.metadata_props},'requires_joint_readout':'measured_qdot_62_65_rad_s'})
    onnx.checker.check_model(a);onnx.save(a,f)
    y=run_onnx(f,x)
    error=float(abs(y-net(x)).max())
    assert math.isfinite(error) and error<1e-4,error
    write(d/'export.json',dict(actor=sha(f),checkpoint=sha(ck),max_error=error,n=len(x),params=54844))
    return error
def run_onnx(f,x):
    import onnxruntime as ort
    c=ort.SessionOptions();c.intra_op_num_threads=1;c.inter_op_num_threads=1
    sess=ort.InferenceSession(str(f),sess_options=c,providers=['CPUExecutionProvider'])
    return torch.from_numpy(sess.run(None,{'observations':x.detach().contiguous().numpy()})[0])
def actor_digest(net):
    h=hashlib.sha256()
    for k,v in net.named_parameters():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def preflight():
    verify()
    torch.set_num_threads(1)
    x=examples().float().contiguous()
    roll=source/'gz/roll+120_arrival_wind0/clean/reference_inputs.csv'
    assert sha(roll)==read(roll.parent/'verified.json')[roll.name]
    z=torch.from_numpy(np.loadtxt(roll,delimiter=',',skiprows=1,usecols=range(21,124),dtype='float32'))
    w=DirectFeedback.roll_weight(z).flatten()
    z=z[w>.95]
    assert len(z)>0 and x.shape[1]==103
    x=torch.cat([x[:192],z[torch.linspace(0,len(z)-1,192).long()],x[192:]])
    assert DirectFeedback.roll_weight(x[:384]).min()==0
    a=run_onnx(A/'actor.onnx',x); hashes={}; result={}
    for l in ['B','C']:
        for s in SEEDS:
            n=construct(l,s)
            h=actor_digest(n); hashes[f'{l}{s}']=h
            out=n(x)
            assert torch.isfinite(out).all()
            delta=float((out.detach()-a).abs().max())
            if l=='B':assert delta<1e-4
            else:assert delta>1e-3
            # No parameter update. Verify finite gradients on live archived observations.
            sub=n(x[:384])
            (sub*torch.randn_like(sub)).mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in n.parameters())
            active=[k for k,p in n.named_parameters() if p.grad.abs().max()>0]
            assert all(any(k.startswith(prefix) for k in active) for prefix in ['features.','response.','roll_response.'])
            result[f'{l}{s}']=dict(max_diff_from_A=delta,gradients_ok=True)
            if s==161:save_actor(n,ROOT/'dry'/l,x)
    assert len(set(hashes.values()))==4
    for s in SEEDS:assert hashes['B'+str(s)]==hashes['B161']
    write(ROOT/'init.json',dict(verified=stamp(),frames=len(x),parameters=54844,hashes=hashes,checks=result))
    print('Verified',len(x),result)
if __name__=='__main__':preflight()
