"""Frozen feedback B. Inputs 62:66 must be measured rad/s, never the old filtered estimate."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from nonlinear_split import ROOT,load_net,export,digest,read,write,torch,np
from verify_split_c0 import Isolated
from torch import nn
import onnx,onnxruntime as ort
class DirectFeedback(Isolated):
    def prepare(self,raw):
        gravity=-9.81*torch.linalg.cross(raw[:,7:10],raw[:,10:13])
        previous=raw[:,19:28]*self.geometry.unit+self.geometry.offset
        baseline=self.geometry.unbias(previous,gravity)
        # Remove static load compensation from held targets before estimating tracking error.
        q=raw[:,3:7]+self.geometry.offset[:4]
        vel=raw[:,62:66]
        error=baseline[:,:4]-q
        # Constant-velocity prediction to the end of one 20 ms hold. Equal blend with nominal.
        observed=baseline[:,:4]-.5*(error-.020*vel).clamp(-.055,.055)
        estimated=torch.cat([observed,baseline[:,4:]],1)
        available,_=self.geometry(estimated,gravity)
        return baseline,gravity,self.signal(baseline,gravity),(self.features(raw)-available)/self.wrench_scale
def build():
    a=load_net()
    ck=ROOT/'precision_mix/checkpoint.pt'
    assert digest(ck)==read(ck.parent/'completion.json')['checkpoint_sha256']
    a.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['actor'])
    b=DirectFeedback(a.features,a.geometry,a.wrench_scale)
    b.load_state_dict(a.state_dict())
    return a.eval(),b.eval(),ck
@torch.no_grad()
def make():
    a,b,ck=build()
    d=HERE.parent/'mainline_comparison/long44/precision_mix'
    x=torch.from_numpy(np.loadtxt(d/'reference_inputs.csv',delimiter=',',skiprows=1,usecols=range(21,124),dtype='float32')[:4300:10].copy())
    qd=np.loadtxt(d/'actuators.csv',delimiter=',',skiprows=1,usecols=range(6,10),dtype='float32')
    x[:,62:66]=torch.tensor(qd[:17200:40])
    neutral=x.clone()
    neutral[:,3:7]=a.prepare(x)[0][:,:4]-a.geometry.offset[:4]
    neutral[:,62:66]=0.
    eq=float((a(neutral)-b(neutral)).abs().max())
    assert eq<3.e-5,eq
    y=b(x)
    unit=b.geometry.unit
    changes={}
    for tag,sl,delta in [('angle',slice(3,7),.003),('rate',slice(62,66),.1),('history',slice(34,62),.1)]:
        z=x.clone();z[:,sl]+=delta
        changes[tag]=int(((b(z)-y).abs().amax(1)>1.e-6).sum())
    assert min(changes['angle'],changes['rate'])>0 and changes['history']==0
    f=HERE/'feedback.onnx'
    export(b,f,ck,x)
    m=onnx.load(f)
    m.metadata_props.add(key='requires_joint_readout',value='measured_qdot_62_65_rad_s')
    onnx.save(m,f)
    write(HERE/'design.json',dict(A=digest(ck.parent/'actor.onnx'),B=digest(f),checkpoint=digest(ck),neutral_max_norm=eq,frames=len(x),affected=changes,
      horizon_s=.020,blend=.5,cap_rad=.055,rule='Only replace the estimated present wrench. Preserve prior commands, allocation, physical model, limits and first tick.',
      gate='Proceed to short training only when nominal and lagged 13 core joint gates, tracking 7/7 and recovery 3/3 pass, and 66s 44 is quiet with full tracking under both profiles.'))
    print(read(HERE/'design.json'))
if __name__=='__main__':make()
