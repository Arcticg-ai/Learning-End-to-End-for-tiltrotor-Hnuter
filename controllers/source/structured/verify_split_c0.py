"""C0 factorial experiment, same takeover anchor, no policy-gradient updates."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import onnx
from prepare_pilot import DATA, PREVIOUS, REPO, digest, read, write
from pilot_actor import model
from c0_joint_benchmark import evaluate
sys.path.insert(0,str(REPO/'training'))
from common import matvec, quaternion_matrix, export
from causal_motion_features import rotation_error, CausalWrenchFeatures
from compose_roll_response import RollResponse, ActuatorGeometry

P = DATA/'ppo_ab_modular_pilot_20261209'
F = P/'frozen'
B = DATA/'c0_joint_hold_20261210'
O = DATA/'c0_split_20261212'
A = DATA/'action_anchor_validation_20261209'
spec = read(F/'causal_teacher.json')
manifest = read(F/'gazebo_model.json')
checkpoint = PREVIOUS/'roll_blend/seed_161/structured_response/actor.pt'
prior = B/'C0_trims/checkpoint.pt'

class Split(nn.Module):
    """Linear heads in body coordinates. No teacher weights in inference."""
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.tensor(manifest['base_link_com_urdf_m']))
        self.register_buffer('limit',torch.tensor(spec['wrench_scale']))
        self.static = nn.Linear(3,6,bias=False)
        self.motion = nn.Linear(9,6,bias=False)
        self.feedback = nn.Linear(12,6,bias=False)

    def signals(self,x):
        u,v=x[:,7:10],x[:,10:13]
        up=torch.linalg.cross(u,v)
        inv=torch.stack((u,v,up),2)
        rel=inv@quaternion_matrix(x[:,93:97])
        w=matvec(inv,x[:,100:103])
        c=matvec(rel,self.center.expand_as(w))
        vel=matvec(inv,x[:,97:100])+torch.linalg.cross(w,c)
        errors=torch.cat((x[:,:3],vel-x[:,28:31],rotation_error(rel),w-5*x[:,31:34]),1)
        alpha=matvec(rel,x[:,77:80])
        acc=matvec(rel,x[:,74:77])+torch.linalg.cross(alpha,c)+torch.linalg.cross(w,torch.linalg.cross(w,c))
        spin=w[:,[1,2,0]]*w[:,[2,0,1]]
        return up,torch.cat((acc,alpha,spin),1),errors

    def forward(self,x):
        up,motion,err=self.signals(x)
        return (self.static(up)+self.feedback(err)).clamp(-self.limit,self.limit)+self.motion(motion)

class OldRequest(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.old=old
    def forward(self,x):
        return self.old.request(x)*self.old.wrench_units

class OldOutput(nn.Module):
    def __init__(self,head,old):
        super().__init__()
        self.features,self.old=head,old
    def forward(self,x):
        return self.old.command(x,self.features(x)/self.old.wrench_units)

class Isolated(RollResponse):
    # The allocation gate only needs current gravity, never target orientation.
    @staticmethod
    def roll_weight(raw):
        up=torch.linalg.cross(raw[:,7:10],raw[:,10:13])
        w=((.99-up[:,2:3])/.12).clamp(0.,1.)*((.22-up[:,:1].abs())/.13).clamp(0.,1.)
        return w.square()*(3.-2.*w)

def actor(head,closed):
    if digest(prior)!=read(prior.parent/'completion.json')['checkpoint_sha256']:
        raise RuntimeError('C0 changed')
    old=model('C0_trim')
    old.load_state_dict(torch.load(prior,map_location='cpu',weights_only=True)['actor'])
    if head is None: head=OldRequest(old)
    if not closed: return OldOutput(head,old).eval()
    metadata={v.key:v.value for v in onnx.load(F/'seed161.onnx').metadata_props}
    assert digest(checkpoint)==metadata['actor_checkpoint_sha256']
    g=ActuatorGeometry(read(F/'geometry.json'),manifest,read(F/'gazebo_contract.json')['servos'])
    obj=Isolated(head,g,spec['wrench_scale'])
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
    for name in ['response','roll_response']:
        getattr(obj,name).load_state_dict({k.split('.',1)[1]:v for k,v in weights.items() if k.startswith(name+'.')})
    return obj.eval()

@torch.no_grad()
def fit():
    files=sorted((P/'C0_teacher').glob('*/teacher.npz'))
    bank=[]
    for path in files:
        with np.load(path) as f:
            for k in np.unique(f['case']):
                ix=f['case']==k
                bank.append((f['raw'][ix],f['wrench'][ix]))
    x,y=[torch.from_numpy(np.concatenate(z)) for z in zip(*bank)]
    assert len(bank)==29 and len(x)==39146
    oracle=CausalWrenchFeatures(spec,manifest['base_link_com_urdf_m'])
    replay=(oracle(x)-y).abs().amax(0)
    print('label parity',replay)
    assert max(replay)<.001
    # Paired counterfactual with only the 12 tracking-error columns zeroed.
    oracle.gain[:,:12].zero_()
    base=oracle(x)
    net=Split()
    up,motion,e=net.signals(x)
    def regress(inputs,targets):
        assert torch.linalg.matrix_rank(inputs.double())==inputs.shape[1]
        return torch.linalg.lstsq(inputs.double(),targets.double()).solution.T.float()
    weights=regress(torch.cat((up,motion),1),base)
    net.static.weight.copy_(weights[:,:3])
    net.motion.weight.copy_(weights[:,3:])
    free=((y-net.motion(motion)).abs()<net.limit-1e-4).all(1)
    net.feedback.weight.copy_(regress(e[free],(y-base)[free]))
    err=net(x)-y
    audit=dict(n_flights=len(bank),frames=len(x),unclipped=int(free.sum()),teacher_replay_max=replay.tolist(),
        fit_rmse=err.square().mean(0).sqrt().tolist(),fit_max=err.abs().amax(0).tolist(),
        zero_error=int(torch.count_nonzero(net.feedback(torch.zeros_like(e)))),
        hashes={str(k):digest(k) for k in files+[checkpoint,prior,Path(__file__)]})
    write(O/'fit.json',audit)
    print('fit',audit['fit_rmse'])
    return net,x

def build():
    O.mkdir(exist_ok=True)
    net,x=fit()
    for label,head,closed in [('split_both',net,True),('split_request',net,False),('split_alloc',None,True)]:
        folder=O/label
        folder.mkdir(exist_ok=True)
        if (folder/'completion.json').exists(): raise FileExistsError(label)
        module=actor(head,closed)
        ck=folder/'model.pt'
        torch.save(module.state_dict(),ck)
        export(module,folder/'actor.onnx',ck,x)
        write(folder/'completion.json',dict(actor_sha256=digest(folder/'actor.onnx'),checkpoint_sha256=digest(ck),
              anchor='start_absolute',new_request=head is not None,isolated_allocation=closed))
        print('exported',label)

if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='build': build()
    else:
        for label in sys.argv[1:]:
            evaluate(P,A,O/'gazebo',O/label)
