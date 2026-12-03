"""Single-GPU worker, run identically by the local and SSH training hosts."""
import argparse
from contextlib import contextmanager
import msvcrt
import os
from pathlib import Path
import subprocess
import sys

# The detached embeddable Windows interpreter may omit the script directory.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import ARMS, ROOT, SEED, train
from ynet.study import write_json


@contextmanager
def lease(lock,wait=False):
    with lock.open('a+b') as f:
        if not f.seek(0,os.SEEK_END):
            f.write(b'1')
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def execute(job,inputs,arms,epochs,seed=SEED):
    state=ROOT/'state'/'queues'
    state.mkdir(exist_ok=True,parents=True)
    receipt=state/(job+'.json')
    queue=dict(stage=job,host=os.environ.get('COMPUTERNAME',''),pid=os.getpid(),arms=arms,epochs=epochs,seed=seed)
    try:
        with lease(state/'gpu.lock',wait=True):
            completed=[]
            for arm in arms:
                write_json(receipt,dict(**queue,status='RUNNING',arm=arm,completed=completed))
                train(arm,ROOT/'state'/'inputs'/inputs,ROOT/'state'/'runs'/job/arm,epochs,seed)
                completed.append(arm)
            write_json(receipt,dict(**queue,status='PASS',completed=completed))
    except Exception as error:
        if isinstance(error,OSError) and getattr(error,'errno',0)==13:
            raise RuntimeError('The GPU already has a protected queue') from error
        write_json(receipt,dict(**queue,status='FAIL',error=str(error)))
        raise


def launch(job,inputs,arms,epochs,seed=SEED):
    outdir=ROOT/'state'/'queues'
    outdir.mkdir(exist_ok=True,parents=True)
    args=[sys.executable,'-B','-u',str(Path(__file__)),'work',job,inputs,str(epochs),*arms,'--seed',str(seed)]
    with lease(outdir/'gpu.lock'),(outdir/(job+'.out.log')).open('ab') as log:
        flags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        options=dict(cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        try:
            process=subprocess.Popen(args,**options,creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
        except PermissionError:
            process=subprocess.Popen(args,**options,creationflags=flags)
        write_json(outdir/(job+'.json'),dict(status='STARTING',pid=process.pid,arms=arms,epochs=epochs,seed=seed))
    print(process.pid,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('work','launch'))
    p.add_argument('job')
    p.add_argument('inputs')
    p.add_argument('epochs',type=int)
    p.add_argument('arms',choices=ARMS,nargs='+')
    p.add_argument('--seed',type=int,default=SEED)
    a=p.parse_args()
    if any(not key.replace('_','').isalnum() for key in (a.job,a.inputs)):
        p.error('Expected safe job and input names')
    (execute if a.mode=='work' else launch)(a.job,a.inputs,a.arms,a.epochs,a.seed)
