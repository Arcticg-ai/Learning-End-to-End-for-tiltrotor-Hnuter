"""G3 public interface. Only goal_motion has trainable parameters."""
from design import *
from structured import construct,torch,nn,examples,save_actor,actor_digest,ActuatorGeometry
from nonlinear_split import Nonlinear
from causal_motion_features import rotation_error
from common import matvec,quaternion_matrix
import hashlib

def parent(seed):
    d=OLD/'actors'/f'G3_{seed}'
    meta=read(d/'export.json')
    assert sha(d/'model.pt')==meta['checkpoint'] and sha(d/'actor.onnx')==meta['actor']
    return d/'model.pt'

def fields(x,center):
    u,v=x[:,7:10],x[:,10:13]
    up=torch.linalg.cross(u,v)
    inv=torch.stack((u,v,up),2)
    rel=inv@quaternion_matrix(x[:,93:97])
    w=matvec(inv,x[:,100:103])
    c=matvec(rel,center.expand_as(w))
    vel=matvec(inv,x[:,97:100])+torch.linalg.cross(w,c)
    err=torch.cat((x[:,:3],vel-x[:,28:31],rotation_error(rel),w-5*x[:,31:34]),1)
    alpha=matvec(rel,x[:,77:80])
    acc=matvec(rel,x[:,74:77])+torch.linalg.cross(alpha,c)+torch.linalg.cross(w,torch.linalg.cross(w,c))
    spin=w.roll(-1,1)*w.roll(1,1)
    return up,torch.cat((acc,alpha,spin),1),err

class GoalMotion(Nonlinear):
    def signals(self,x):return fields(x,self.center)
    def attach(self):
        self.goal_motion=nn.Sequential(nn.Linear(19,64,bias=False),nn.Tanh(),
             nn.Linear(64,48,bias=False),nn.Tanh(),nn.Linear(48,6,bias=False))
        nn.init.zeros_(self.goal_motion[-1].weight)
        self.register_buffer('unit_goal',torch.tensor([12.,12.,12.,1.3,.75,1.3]))
        self.sampled=None
    @staticmethod
    def components(e):
        p,v,r,w=e.split(3,1)
        d=p.norm(dim=1,keepdim=True);a=r.norm(dim=1,keepdim=True)
        close=-(p*v).sum(1,keepdim=True)/d.clamp_min(.03)
        spin=-(r*w).sum(1,keepdim=True)/a.clamp_min(.03)
        return p,v,r,w,d,a,close,spin
    def encode(self,g,e):
        p,v,r,w,d,a,close,spin=self.components(e)
        return torch.cat((p,v,r,w*.5,d,a,close,spin*.5,g),1).clamp(-4,4)
    def mean(self,x):
        g,_,e=self.signals(x)
        return self.goal_motion(self.encode(g,e))
    def requests(self,x):
        g,m,e=self.signals(x)
        p,v,r,w,d,a,close,spin=self.components(e)
        # Unit derivative at trim. Only position and attitude deviations use
        # bounded normalization. Rates, gravity and actuator limits are unchanged.
        p0=p/(1+(d/.26)**4)**.25
        r0=r/(1+(a/.24)**4)**.25
        eh=torch.cat([p0,v,r0,w],1)
        base=self.static(g)+self.gravity_delta(g)+self.feedback(eh)+self.feedback_delta(eh)
        z=self.goal_motion(self.encode(g,e)) if self.sampled is None else self.sampled
        # Zero at equilibrium; angular and translational motion can coordinate.
        energy=(d/.23)**2+(a/.24)**2+v.square().sum(1,keepdim=True)+(w*.55).square().sum(1,keepdim=True)
        envelope=energy/(1+energy)
        delta=self.unit_goal*envelope*torch.tanh(z)
        ff=self.motion(m)+self.motion_delta(m)
        return base,delta,ff,eh,envelope
    def forward(self,x):
        base,delta,ff,_,_=self.requests(x)
        return (base+delta).clamp(-self.limit,self.limit)+ff

def make(seed,original=False):
    net=construct('C',seed)
    net.load_state_dict(torch.load(parent(seed),map_location='cpu',weights_only=True)['actor'])
    net.requires_grad_(False)
    if not original:
        torch.manual_seed(seed+34000)
        net.features.__class__=GoalMotion
        net.features.attach()
    return net

def fixed(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        if k.startswith('features.goal_motion.') or k=='features.unit_goal':continue
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def learn(net):
    return [(k,p) for k,p in net.named_parameters() if p.requires_grad]
def publish(net,seed,kind):
    d=RUN/'actors'/f'{kind}_{seed}'
    base=make(seed,True)
    assert fixed(net)==fixed(base)
    assert all(k.startswith('features.goal_motion.') for k,p in learn(net))
    x=examples()
    err=save_actor(net.cpu().eval(),d,x)
    meta=read(d/'export.json')
    meta.update(parent=sha(parent(seed)),frozen=fixed(base),params=sum(p.numel() for p in net.parameters()),
         trainable=sum(p.numel() for _,p in learn(net)),learned=[k for k,p in learn(net)])
    write(d/'export.json',meta)
    return err
def selected(net,x,z):
    assert net.features.sampled is None
    try:
        net.features.sampled=z
        return net(x)
    finally:net.features.sampled=None
if __name__=='__main__':
    import tempfile
    from graph_ops import fast
    torch.set_num_threads(1)
    verify();guard()
    for seed in SEEDS:
        m=make(seed)
        x=examples()[:256].contiguous().clone()
        x[:,74:80]=0;x[:,97:103]=0
        x[:,:3]=.6*torch.randn_like(x[:,:3])
        g,b,e=m.features.signals(x)
        assert not b.count_nonzero() and m.features.encode(g,e).shape[1]==19
        assert fixed(m)==fixed(make(seed,True))
        v=m.features.mean(x)
        assert torch.count_nonzero(v)==0
        out=m(x)
        assert torch.equal(out,selected(m,x,v))
        out.square().mean().backward()
        assert m.features.goal_motion[-1].weight.grad.norm()>0
        assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
        with torch.no_grad():
            y=x.clone();y[:,7:13]=torch.tensor([1,0,0,0,1,0.]);y[:,93:97]=torch.tensor([1.,0,0,0])
            y[:,:3]=0;y[:,28:34]=0
            assert torch.equal(m(y),make(seed,True)(y))
            assert torch.allclose(fast(m)(x),out,atol=1e-5)
        if '--publish' in sys.argv:err=publish(make(seed),seed,'Init')
        else:
            with tempfile.TemporaryDirectory() as tmp:err=save_actor(make(seed),Path(tmp),examples())
        print('preflight',seed,err,'grad',m.features.goal_motion[-1].weight.grad.norm().item(),'frozen',fixed(m)[:12],flush=True)
