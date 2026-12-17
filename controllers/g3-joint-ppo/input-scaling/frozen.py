"""Apply the 84% baseline input map to its pre-PPO checkpoint. No updates."""
from pathlib import Path
import sys,os
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'hnuter_goal_motion_20261217'))
from design import *
work=RUN.parent/'ppo_attribution_20261217'
reports=root.parent/'output'/root.name
key='PrePPO_fix'
target=work/'actors'/key
def export():
    from actors import make,torch,save_actor,examples,fixed
    torch.set_num_threads(1)
    assert sha(S0)==read(S0.parent/'completion.json')['checkpoint_sha256']
    base=OLD/'actors/G3_0'
    assert sha(base/'model.pt')==read(base/'export.json')['checkpoint']
    assert sha(S0)==read(base/'export.json')['parent']
    ref=torch.load(S0,weights_only=True,map_location='cpu')['actor']
    exported=torch.load(base/'model.pt',weights_only=True,map_location='cpu')['actor']
    assert ref.keys()==exported.keys() and all(torch.equal(v,exported[k]) for k,v in ref.items())
    model=make(161)
    state=model.state_dict()
    for k,v in ref.items():state[k]=v
    model.load_state_dict(state,strict=True)
    model.requires_grad_(False);model.eval()
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in ref.items())
    assert model.features.goal_motion[-1].weight.count_nonzero()==0
    if not (target/'export.json').exists():
        save_actor(model,target,examples())
        meta=read(target/'export.json')
        meta.update(source=sha(S0),frozen=fixed(model),new_trainable=0)
        write(target/'export.json',meta)
    art=read(target/'export.json')
    assert art['source']==sha(S0) and art['frozen']==fixed(model)
    print('S0 confirmed',len(ref),art['actor'])
def configure():
    import bench as b,thermals
    thermals.RUN=work
    b.OUT=work/'gazebo';b.TMP=work/'tmp'
    b.actors[key]=target/'actor.onnx'
    b.actors['G3_0']=OLD/'actors/G3_0/actor.onnx'
    b.oldmodels.append('G3_0')
    return b
def run():
    b=configure()
    b.resource.setrlimit(b.resource.RLIMIT_CORE,(0,0));b.TMP.mkdir(exist_ok=True)
    names=b.SINGLE[::5]+[n for n in b.SINGLE if n not in b.SINGLE[::5]]
    assert len(names)==100
    with b.cf.ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,100,12):
            guard()
            assert all(list(pool.map(b.worker,[(key,n) for n in names[i:i+12]])))
            write(work/'progress.json',dict(done=min(100,i+12),time=stamp()))
if __name__=='__main__': {'export':export,'eval':run}[sys.argv[1]]()
