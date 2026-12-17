"""Residual policy with zero initial change, direct 9-command ONNX deployment."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import onnxruntime as ort
from verify_split_c0 import actor, Split, O, P, DATA, digest, read, write, export, evaluate
from prepare_pilot import OUTER
from launch_fast_split import fast_suite

ROOT=DATA/'nonlinear_split_ppo_20261212'
BASE=O/'gazebo/first_only'
class Residual(nn.Module):
    def __init__(self, scales, units):
        super().__init__()
        self.register_buffer('scales',torch.tensor(scales,dtype=torch.float32))
        self.register_buffer('units',torch.tensor(units,dtype=torch.float32))
        self.mlp=nn.Sequential(nn.Linear(len(scales),32,bias=False),nn.SiLU(),
            nn.Linear(32,32,bias=False),nn.SiLU(),nn.Linear(32,6,bias=False))
        nn.init.zeros_(self.mlp[-1].weight)
    def forward(self,x):
        return self.units*torch.tanh(self.mlp(x/self.scales))

class Nonlinear(Split):
    def __init__(self):
        super().__init__()
        self.gravity_delta=Residual([1]*3,[1.]*3+[.05]*3)
        self.motion_delta=Residual([1.]*3+[2.]*6,[2.]*3+[.2]*3)
        self.feedback_delta=Residual([.05]*3+[.20]*3+[.05]*3+[.25]*3,[3.]*3+[.25]*3)
    def forward(self,x):
        g,m,e=self.signals(x)
        fb=self.feedback(e)+self.feedback_delta(e)
        support=self.static(g)+self.gravity_delta(g)
        return (support+fb).clamp(-self.limit,self.limit)+(self.motion(m)+self.motion_delta(m))

def load_net():
    original=O/'split_both/model.pt'
    assert digest(original)==read(original.parent/'completion.json')['checkpoint_sha256']
    weights=torch.load(original,map_location='cpu',weights_only=True)
    net=actor(Nonlinear(),True)
    missing=net.load_state_dict(weights,strict=False)
    assert all('_delta.' in k for k in missing.missing_keys) and not missing.unexpected_keys
    return net

def samples():
    return torch.cat([torch.from_numpy(np.load(f)['raw'][::9].copy()) for f in sorted((P/'C0_teacher').glob('*/teacher.npz'))])

def export_copy(label):
    folder=ROOT/label
    ck=folder/'checkpoint.pt'
    net=load_net()
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['actor'])
    meta=read(folder/'trained.json')
    assert meta['checkpoint_sha256']==digest(ck)
    export(net,folder/'actor.onnx',ck,samples())
    write(folder/'completion.json',dict(meta,actor_sha256=digest(folder/'actor.onnx'),anchor='first_only'))

@torch.no_grad()
def initial():
    torch.manual_seed(161)
    net=load_net()
    old=actor(Split(),True)
    old.load_state_dict(torch.load(O/'split_both/model.pt',map_location='cpu',weights_only=True))
    x=samples()
    a,b=[torch.cat([m(t) for t in x.split(512)]) for m in [net,old]]
    assert torch.equal(a,b)
    assert net.features.feedback_delta(torch.zeros(1,12)).count_nonzero()==0
    dest=ROOT/'init'
    dest.mkdir(parents=True,exist_ok=False)
    ck=dest/'checkpoint.pt'
    torch.save(dict(actor=net.state_dict()),ck)
    meta=dict(checkpoint_sha256=digest(ck),params=sum(p.numel() for p in net.parameters()),
        new_params=sum(p.numel() for k,p in net.named_parameters() if '_delta.' in k),
        matched_frames=len(a),max_diff=float((a-b).abs().max()))
    write(dest/'trained.json',meta)
    export_copy('init')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    def run(folder):
        f=folder/'actor.onnx'
        assert digest(f)==read(folder/'completion.json')['actor_sha256']
        m=ort.InferenceSession(str(f),opt,providers=['CPUExecutionProvider'])
        return np.concatenate([m.run(None,{'observations':r.numpy()})[0] for r in x.split(256)])
    y=run(dest); z=run(O/'first_only')
    meta['onnx_diff']=float(np.max(abs(y-z)))
    assert meta['onnx_diff'] < 4e-5
    write(ROOT/'parity.json',meta)
    print(meta)

def evaluate_phase(label):
    path=ROOT/'gazebo'
    evaluate(P,O/'once',path,ROOT/label)
    core=read(path/label/'summary.json')
    old=read(BASE/'summary.json')
    assert set(old)==set(core) and len(core)==13
    for k in core:
        assert read(path/label/k/'plan.json')==read(BASE/k/'plan.json')
        cap=read(path/label/k/'capture.json')
        assert cap['actor_sha256']==digest(ROOT/label/'actor.onnx') and cap['anchor']=='first_only'
        assert cap['wind']==core[k]['wind_m_s']
    fast=fast_suite(path,ROOT/label)
    origin=read(path/'init/fast.json')
    gate=dict(quiet=sum(r['joint_pass'] for r in core.values()),
              dynamic=sum(r['strict'] for r in core.values() if r['phase']=='arrival'),
              recovery=sum(r['recovered'] for r in core.values()),
              fast=sum(r['strict'] for r in fast.values()),
              lost_fast=[k for k,r in origin.items() if r['strict'] and not fast[k]['strict']],
              pp_delta_deg=max(r['hold_pp_deg']-old[k]['hold_pp_deg'] if r['full'] else 999 for k,r in core.items()),
              recovery_delta_s=max((r['recovery_phases']['settle_s'] or 999)-old[k]['recovery_phases']['settle_s'] for k,r in core.items() if r['recovery']),
              no_errors=all(r['exit_code']==0 for r in list(core.values())+list(fast.values())))
    gate['passed']=bool(gate['quiet']==13 and gate['dynamic']==7 and gate['recovery']==3 and not gate['lost_fast']
        and gate['pp_delta_deg']<=.1 and gate['recovery_delta_s']<=.15 and gate['no_errors'])
    write(ROOT/label/'gate.json',gate)
    print('gate',label,gate)
    if not gate['passed']: raise SystemExit(3)

if __name__=='__main__':
    torch.set_num_threads(1)
    label=sys.argv[1]
    if label=='init' and not (ROOT/'init/completion.json').exists():initial()
    if not (ROOT/label/'completion.json').exists():export_copy(label)
    evaluate_phase(label)
