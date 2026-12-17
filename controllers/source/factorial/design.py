from pathlib import Path
import sys,os,time,math,json,shutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'hnuter_abc_20261215'))
from study import fx,verify,gate,stamp,read,write,sha,SEEDS
RUN=fx.D/'factorial_20261217'
OUT=HERE.parent/'output'/HERE.name
S0=fx.C.parent/'init/checkpoint.pt'
N,T,UPDATES=768,64,20
def guard():
    gate()
    if (RUN/'PAUSE').exists():raise RuntimeError('PAUSE')
    mem=int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable')).split()[1])/2**20
    if mem<6 or shutil.disk_usage('/').free<10*2**30:raise RuntimeError('reserve RAM or disk')
    return mem
