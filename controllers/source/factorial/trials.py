"""Generate matched, independently randomized training tasks. No public waypoints."""
from design import *
import numpy as np
from types import MethodType
HORIZON=640
def build():
    rows=[]
    rng=np.random.default_rng(729109)
    count=N*len(SEEDS)*2
    h=fx.prior()
    z=np.zeros((count,24,19),np.float32)
    z[:,:,2:15]=np.asarray(h['joint_position_rad']+h['thrust_N']+h['servo_target_rad'])
    t=np.zeros((count,501,13),np.float32)
    lens=[]
    t[:,:,2]=1.5;t[:,:,3]=1.
    def unit():
        v=rng.normal(size=3)
        return v/np.linalg.norm(v)
    for j in range(count):
        k=j%8
        kind='goal' if k<3 else 'track' if k<6 else 'hold'
        p=rng.uniform([-1.6,-1.6,-.55],[1.6,1.6,.85])
        axis=unit()
        if j%13==2:axis=np.array([1.,0.,0.])
        angle=rng.uniform(.08,2.98)*rng.choice([-1,1])
        horizon=int(rng.integers(180,470))
        if kind=='hold':
            length=2
        else:
            length=horizon+21 if kind=='track' else 22
            u=((np.arange(length)-20)/horizon).clip(0.,1.)
            f=u**3*(10-15*u+6*u*u);v=(30*100/horizon)*u*u*(1-u)**2
            if kind=='goal':f[:]=0;f[-1]=1;v[:]=0
            a=f*angle*.5
            t[j,:length,:3]+=f[:,None]*p
            t[j,:length,3]=np.cos(a)
            t[j,:length,4:7]=np.sin(a[:,None])*axis
            t[j,:length,7:10]=v[:,None]*p
            t[j,:length,10:13]=v[:,None]*angle*axis
        lens.append(length)
        row=dict(name='train_%04d'%j,kind=kind)
        if k in (2,5,7):
            half=rng.uniform(.015,.09);r=unit()
            row['validation_pulse']=dict(control_tick=int(rng.integers(85 if k!=2 else 300,445)),
               position_step_m=(unit()*rng.uniform(.02,.15)).tolist(),velocity_step_m_s=(unit()*rng.uniform(.05,.45)).tolist(),
               rotation_body_wxyz=[math.cos(half),*(math.sin(half)*r).tolist()],body_rate_step_rad_s=(unit()*rng.uniform(.1,.72)).tolist())
        rows.append(row)
    return (tuple(r['name'] for r in rows),t,z[:,0,2:11],z[:,0,11:15],lens,
        (z[:,:,0].astype('int64'),z[:,:,1],z[:,:,2:11],z[:,:,11:15],z[:,:,15:])),rows
def instrument(e,rows):
    import episodes,torch
    episodes.N=N
    episodes.attach(e,rows)
    e.roles.zero_();e.full_count=len(rows);e.reference_pool=torch.arange(len(rows),device=e.device)
    e.bootstrap=None
    def done(self):
        death,timeout=super(type(self),self)._get_dones()
        return death,timeout|(self.episode_length_buf>=HORIZON)
    e._get_dones=MethodType(done,e)
    return e
def rewind(e):
    import torch
    torch.manual_seed(30161)
    e.reference_rng.manual_seed(49712)
    e.npulse.zero_();e.nresets.zero_();e.tally.zero_();e.error_accum.zero_()
    e.orders=[]
    for k,s in enumerate(SEEDS):
        e.streams[k].manual_seed(21773+s)
        gen=torch.Generator(device=e.device).manual_seed(82000+s)
        e.orders.append(torch.cat([torch.randperm(N,device=e.device,generator=gen)+N*(k+3*j) for j in range(2)]))
    e.windows.i=0
    e.windows.hist.zero_()
    return e.reset(seed=30161)[0]
