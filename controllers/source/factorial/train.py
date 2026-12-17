"""2x2 matched PPO, one arm at a time, three independent seeds in one scene."""
from design import *
import argparse,traceback,hashlib,subprocess
from isaaclab.app import AppLauncher
ap=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(ap)
args=ap.parse_args()
guard();verify()
args.num_envs=N*len(SEEDS);args.seed=30161
args.episode_seconds=25.;args.full_reference_training=True;args.gyro_delay_ticks=1
app=AppLauncher(args).app
from actors import make,group,counts,publish,torch,nn
from graph_ops import fast
from policy import apply_target,ppo_ratio
from ground import local_ground
from episodes import inspect_inputs
import trials
from isaac_adapter import _make_env
dev=args.device
gamma=.996;lam=.98
def hw():
    mem=guard()
    fr,total=torch.cuda.mem_get_info()
    temp=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],timeout=8,text=True).splitlines()[0])
    info=dict(free_ram_gib=round(mem,2),free_gpu_gib=round(fr/2**30,2),gpu_C=temp)
    if fr<1.5*2**30 or temp>=82:raise RuntimeError(info)
    return info
class Policy:
    def __init__(self,arm,seed):
        self.s=seed;self.arm=arm
        self.net=fast(make(arm).to(dev))
        self.origin={k:p.detach().clone() for k,p in self.net.named_parameters()}
        torch.manual_seed(seed)
        self.value=nn.Sequential(nn.Linear(114,192),nn.ELU(),nn.Linear(192,128),nn.ELU(),nn.Linear(128,1)).to(dev)
        self.std=torch.tensor([.012]*4+[.055]*5,device=dev)
        self.params=[p for p in self.net.parameters() if p.requires_grad]
        self.g=torch.Generator(device=dev).manual_seed(2101+seed)
        self.perm=torch.Generator(device=dev).manual_seed(5101+seed)
        if arm!=4:
            self.opt=torch.optim.Adam([dict(params=[p for k,p in self.net.named_parameters() if group(k)==g],lr=lr)
                for g,lr in [('outer',3e-5),('allocation',4e-6)]],eps=1e-5)
            self.critic=torch.optim.Adam(self.value.parameters(),lr=4e-4,eps=1e-5)
        self.graph=None
    def val(self,c):return self.value(c.clamp(-20,20)).flatten()
    @torch.no_grad()
    def act(self,x,c):
        if self.graph is None:
            self.input=x.contiguous().clone()
            s=torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):eager=self.net(self.input)
            torch.cuda.current_stream().wait_stream(s)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.output=self.net(self.input)
            self.graph.replay()
            torch.testing.assert_close(self.output,eager,rtol=1e-5,atol=5e-5)
        self.input.copy_(x);self.graph.replay()
        m=self.output.clone()
        if self.arm==4:return m,m,torch.zeros_like(m[:,0])
        return m,m+torch.randn(m.shape,device=dev,generator=self.g)*self.std,self.val(c)
    def changes(self):
        out={g:sum(float((p.detach()-self.origin[k]).square().sum()) for k,p in self.net.named_parameters() if group(k)==g)**.5 for g in counts(self.net)}
        assert all((v>0)==(counts(self.net)[k]>0) for k,v in out.items()),out
        return out
    def update(self,x,c,old,y,used,adv,ret):
        valid=used.any(1)
        a=(adv-adv[valid].mean())/(adv[valid].std()+1e-7)
        met=[]
        for epoch in range(2):
            for ix in torch.randperm(len(x),device=dev,generator=self.perm).chunk(4):
                pred=self.net(x[ix])
                lp,div=ppo_ratio(pred,old[ix],y[ix],self.std,self.std,used[ix])
                w=valid[ix].float();den=w.sum().clamp_min(1)
                kl=(div*w).sum()/den
                if not met:assert kl.item()<1e-5,kl.item()
                ratio=lp.clamp(-15,15).exp()
                pg=-(torch.minimum(ratio*a[ix],ratio.clamp(.8,1.2)*a[ix])*w).sum()/den
                # Smooth KL penalty keeps every arm on exactly eight updates per block.
                self.opt.zero_grad(set_to_none=True)
                (pg+0.6*kl).backward()
                norm=nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
                self.opt.step()
                vl=(self.val(c[ix])-ret[ix]).square().mean()
                self.critic.zero_grad(set_to_none=True);vl.backward()
                nn.utils.clip_grad_norm_(self.value.parameters(),1.,error_if_nonfinite=True)
                self.critic.step()
                met.append(torch.stack([pg.detach(),vl.detach(),kl.detach(),norm.detach()]))
        pg,vl,kl,gn=torch.stack(met).mean(0).tolist()
        if kl>.012:
            for g in self.opt.param_groups:g['lr']*=.65
        return dict(pg=pg,vl=vl,kl=kl,grad=gn,updates=len(met),delta=self.changes())
def restored(net,arm):
    m=make(arm);m.load_state_dict(net.state_dict());return m
def flight(e,arm):
    agents=[Policy(arm,s) for s in SEEDS]
    o=trials.rewind(e)
    x,c,mask=inspect_inputs(e,o)
    assert not mask.any() and x.shape==(args.num_envs,103)
    initial=hashlib.sha256(e.case_id.cpu().numpy().tobytes()).hexdigest()
    assert e.case_id.unique().numel()==N*3
    started=time.monotonic();log=[]
    for u in range(1,UPDATES+1):
        batch=[]
        with torch.no_grad():
            for tick in range(T):
                parts=[a.act(xx,cc) for a,xx,cc in zip(agents,x.split(N),c.split(N))]
                m,y,v=[torch.cat(z) for z in zip(*parts)]
                cmd=apply_target(e,y,x,mask)
                if tick==0:
                    servo=e._rotors.servo
                    latch=(servo.ticks%8==0).clone();held=servo.held.clone()
                e.final_context=c
                o,r,dead,trunc,_=e.step(cmd)
                live=~(dead|trunc)
                if tick==0:
                    q=(cmd[:,:4]*.25+e.gimbal_nominal).clamp(e._rotors.lower,e._rotors.upper)
                    assert ((q-servo.held).abs()*live[:,None]).amax()<1e-5
                    assert ((held-servo.held).abs()*(live&~latch)[:,None]).amax()==0
                    assert ((e._action_thrust_force-(cmd[:,4:]*.5+e._rotors.trim)).abs()*live[:,None]).amax()<1e-5
                rew=r.clone()
                if arm!=4 and e.bootstrap is not None:
                    ids,term=e.bootstrap
                    for i,a in enumerate(agents):
                        match=ids//N==i
                        rew[ids[match]]+=gamma*a.val(term[match])
                batch.append((x,c,m,y,mask,v,rew,live,r.clone()))
                x,c,mask=inspect_inputs(e,o)
            X,C,M,Y,U,V,R,L,score=[torch.stack(z) for z in zip(*batch)]
            assert all(torch.isfinite(z).all() for z in (X,C,Y,R,V))
            if arm!=4:
                nv=torch.cat([a.val(cc) for a,cc in zip(agents,c.split(N))])
                G=torch.empty_like(V);gae=0.
                for t in reversed(range(T)):
                    gae=R[t]+gamma*L[t]*nv-V[t]+gamma*lam*L[t]*gae
                    G[t]=gae;nv=V[t]
                ret=G+V
        rows=[]
        for i,a in enumerate(agents):
            ix=slice(i*N,(i+1)*N)
            met={} if arm==4 else a.update(*[z[:,ix].flatten(0,1) for z in (X,C,M,Y,U,G,ret)])
            p,ang,_,swing=(e.error_accum[ix].mean(0)/T).tolist()
            ok,hold,hok,window,sat,fail,timeout,_=e.tally[ix].sum(0).tolist()
            rows.append(dict(seed=a.s,reward_s=100*score[:,ix].mean().item(),pos_cm=100*p,att_deg=math.degrees(ang),
                in_band=ok/(N*T),hold=hold/(N*T),quiet_window=window/(N*T),sat=sat/(N*T),deaths=int(fail),timeouts=int(timeout),**met))
        e.error_accum.zero_();e.tally.zero_()
        status=dict(time=stamp(),arm=arm,block=u,per_seed=u*N*T,elapsed=round(time.monotonic()-started,1),
             pulses=int(e.npulse),initial=initial,rows=rows,**hw())
        log.append(status)
        write(RUN/f'G{arm}_history.json',log)
        print('block',arm,u,status['elapsed'],status['free_gpu_gib'],[round(z.get('kl',0),6) for z in rows],flush=True)
        if arm!=4 and u in [10,20]:
            ck=RUN/f'G{arm}_{u}.pt';temp=ck.with_suffix('.pending')
            torch.save([dict(seed=a.s,actor=a.net.state_dict(),critic=a.value.state_dict(),optimizer=a.opt.state_dict(),value_opt=a.critic.state_dict()) for a in agents],temp)
            temp.replace(ck)
    if arm!=4:
        for a in agents:publish(restored(a.net,arm),RUN/'actors'/f'G{arm}_{a.s}')
    else:assert all(not a.params for a in agents)
    write(RUN/f'G{arm}_done.json',status)
def main():
    import gc
    torch.set_num_threads(1)
    bank,plans=trials.build()
    desc=dict(source={f.name:sha(f) for f in [HERE/q for q in ('actors.py','train.py','design.py','trials.py','graph_ops.py')]},
            parent=sha(S0),rows=hashlib.sha256(bank[1].tobytes()+json.dumps(plans).encode()).hexdigest(),
            lanes=N,rollout=T,updates=UPDATES,seeds=list(SEEDS),gamma=gamma,gae=lam,steps=N*T*UPDATES)
    if list(RUN.glob('G*_history.json')):assert read(RUN/'design.json')==desc
    write(RUN/'design.json',desc)
    with local_ground():e=trials.instrument(_make_env(args,bank),plans)
    del bank
    assert e._rotors.servo.period==8 and abs(e.step_dt-.01)<1e-6 and e.cfg.sim.dt==.0025
    for arm in (3,4,1,2):
        if (RUN/f'G{arm}_done.json').exists():continue
        print('begin',arm,stamp(),hw(),flush=True)
        flight(e,arm)
        gc.collect();torch.cuda.empty_cache()
    e.close()
    stats=[read(RUN/f'G{a}_done.json') for a in [1,2,3,4]]
    assert len({i['initial'] for i in stats})==1
    write(RUN/'complete.json',dict(finished=stamp(),stats=stats))
try:main()
except BaseException:
    traceback.print_exc()
    write(RUN/'failure.json',dict(time=stamp(),trace=traceback.format_exc()))
    raise
finally:app.close()
