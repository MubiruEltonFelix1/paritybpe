"""Train matched 1K tiny LMs for all five seeds and four methods, preserving checkpoints."""
import argparse, pathlib, subprocess, os, concurrent.futures, sys, shutil, json
from run_sweep import SEEDS
p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--work",type=pathlib.Path,required=True);p.add_argument("--output",type=pathlib.Path,required=True);p.add_argument("--workers",type=int,default=3);args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
modes=["pooled","balanced","fairmax","parity"]
cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else []
jobs=[(seed,m) for seed in SEEDS for m in modes]
def run(job,slot):
    seed,m=job
    d=args.work/f"lm-{seed}";meta=d/f"{m}-lm.json";cp=d/f"{m}-lm-weights.npz"
    if meta.exists() and cp.exists():return job
    cmd=[sys.executable,"research/train_tiny_lm.py","--data",str(args.data),"--out",str(d),"--mode",m,"--seed",str(seed),"--external",str(args.work/"mptc-eval.json")]
    if cpus and shutil.which("taskset"):
        subset=cpus[slot::args.workers];cmd=["taskset","-c",",".join(map(str,subset)),*cmd]
    env=os.environ.copy();env.update({"OMP_NUM_THREADS":str(max(1,len(cpus)//args.workers)),"OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})
    with (d/f"{m}.log").open("w") as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert meta.is_file() and cp.is_file()
    return job
# Assign jobs to fixed CPU subsets in independent queues, no overlap between concurrent runs.
def worker(slot):
    done=[]
    for job in jobs[slot::args.workers]:
        done.append(run(job,slot));print("LM trained",job,flush=True)
    return done
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as e:list(e.map(worker,range(args.workers)))
    result=[]
    for seed,m in jobs:
        d=args.work/f"lm-{seed}"
        v=json.loads((d/f"{m}-lm.json").read_text());v["method"]="adaptive" if m=="parity" else m
        result.append(v)
    (args.output/"lm-per-run.json").write_text(json.dumps(result,indent=2))
    print("LM SWEEP COMPLETE",len(result),flush=True)
