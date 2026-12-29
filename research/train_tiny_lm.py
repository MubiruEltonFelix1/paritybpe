"""Controlled CPU-friendly JAX character-byte normalized next-token modeling pilot.

Identical raw training sentence schedule, architecture, vocabulary dimension, seed,
steps and padded tensor compute across the three learned tokenizers. Long training
sentences are truncated to the first context window; evaluation scores every
token with per-window BOS resets. No claim of downstream task accuracy.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
import argparse, time, json, math, random
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from paritybpe import BPE, LANGS
from run_benchmark import rows
MODES=("pooled","balanced","parity","fairmax")
BOS=1024; PAD=1025; N_VOCAB=1026

def init(seed,dim,context,layers):
    rng=np.random.default_rng(seed)
    def mat(shape,scale=.02):return jnp.asarray(rng.standard_normal(shape).astype(np.float32)*scale)
    def block():
        return {"qkv":mat((dim,dim*3),1/math.sqrt(dim)),
         "out":mat((dim,dim),1/math.sqrt(dim*2)),
         "ff1":mat((dim,dim*2),1/math.sqrt(dim)),
         "ff2":mat((dim*2,dim),1/math.sqrt(dim*4))}
    return {"emb":mat((N_VOCAB,dim)), "pos":mat((context,dim)), "blocks":[block() for _ in range(layers)]}

def norm(x):
    return (x-x.mean(-1,keepdims=True))*jax.lax.rsqrt(jnp.var(x,axis=-1,keepdims=True)+1e-5)
def forward(p,tokens,heads):
    x=p["emb"][tokens]+p["pos"][:tokens.shape[1]]
    b,t,d=x.shape; h=d//heads
    mask=jnp.tril(jnp.ones((t,t),dtype=bool))
    for m in p["blocks"]:
        q,k,v=jnp.split(norm(x)@m["qkv"],3,axis=-1)
        q=q.reshape(b,t,heads,h);k=k.reshape(b,t,heads,h);v=v.reshape(b,t,heads,h)
        score=jnp.einsum("bthd,bshd->bhts",q,k)/math.sqrt(h)
        att=jax.nn.softmax(jnp.where(mask[None,None,:,:],score,-1e9),axis=-1)
        y=jnp.einsum("bhts,bshd->bthd",att,v).reshape(b,t,d)
        x=x+y@m["out"];x=x+jax.nn.gelu(norm(x)@m["ff1"])@m["ff2"]
    return norm(x)@p["emb"].T

def ce(p,x,y,mask,heads):
    logits=forward(p,x,heads);logp=jax.nn.log_softmax(logits,axis=-1)
    selected=jnp.take_along_axis(logp,y[...,None],axis=-1)[...,0]
    return -jnp.sum(selected*mask),mask.sum()

def functions(heads):
    def loss(p,x,y,mask):
        s,n=ce(p,x,y,mask,heads);return s/jnp.maximum(n,1)
    @jax.jit
    def step(p,m,v,t,x,y,mask):
        loss_val,g=jax.value_and_grad(loss)(p,x,y,mask)
        gnorm=jnp.sqrt(sum(jnp.sum(z*z) for z in jax.tree_util.tree_leaves(g)))
        g=jax.tree_util.tree_map(lambda z:z*jnp.minimum(1.0,1.0/(gnorm+1e-8)),g)
        m=jax.tree_util.tree_map(lambda a,b:.9*a+.1*b,m,g)
        v=jax.tree_util.tree_map(lambda a,b:.999*a+.001*(b*b),v,g)
        lr=0.002*jnp.minimum(1,t/20)
        p=jax.tree_util.tree_map(lambda w,a,b:w-lr*((a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8)+.01*w),p,m,v)
        return p,m,v,loss_val
    @jax.jit
    def score(p,x,y,mask):return ce(p,x,y,mask,heads)
    return step,score

def packed(seqs,length,batch=None):
    b=batch or len(seqs);x=np.full((b,length),PAD,np.int32);y=x.copy();mask=np.zeros((b,length),np.float32)
    for i,seq in enumerate(seqs):
        seq=seq[:length];n=len(seq)
        if n:x[i,:n]=[BOS]+seq[:-1];y[i,:n]=seq;mask[i,:n]=1
    return x,y,mask

def eval_split(p,score,enc,samples,length,batch):
    results={}
    for lang in LANGS:
        seqs=[];bytes_count=0;total_tokens=0
        for row in samples:
            text=row[lang];ids=enc.encode(text);bytes_count+=len(text.encode());total_tokens+=len(ids)
            seqs.extend([ids[i:i+length] for i in range(0,len(ids),length)])
        start=time.monotonic();nll=n=0.0
        for i in range(0,len(seqs),batch):
            s,t=score(p,*packed(seqs[i:i+batch],length,batch));nll+=float(s);n+=float(t)
        elapsed=time.monotonic()-start
        assert n==total_tokens
        results[lang]={"bpb":round(nll/math.log(2)/bytes_count,5),"nll_nats":round(nll,5),
            "tokens":total_tokens,"bytes":bytes_count,"sentences":len(samples),
            "teacher_forced_tokens_per_second":round(n/max(.001,elapsed),2),"eval_windows":len(seqs)}
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,default=Path("dist/research"));p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--steps",type=int,default=250);p.add_argument("--batch",type=int,default=24);p.add_argument("--context",type=int,default=64);p.add_argument("--dim",type=int,default=48);p.add_argument("--heads",type=int,default=4);p.add_argument("--layers",type=int,default=2);p.add_argument("--seed",type=int,default=42);p.add_argument("--external",type=Path,help="Optional pre-frozen external alignment JSON; evaluation only");a=p.parse_args()
    if a.dim%a.heads:raise ValueError("dim must divide heads")
    enc=BPE(json.loads((a.out/f"{a.mode}.json").read_text())["merges"]);assert len(enc.vocab)==1024
    train_rows=rows(a.data/"train.jsonl");dev=rows(a.data/"dev.jsonl");test=rows(a.data/"test.jsonl")
    sample=random.Random(a.seed).sample(train_rows,min(len(train_rows),6000))
    # Flatten all languages in a stable order, then sample the exact same
    # raw sentence indices for each tokenizer using identical seed.
    texts=[r[l] for r in sample for l in LANGS]; print(a.mode,"encoding",len(texts),"sentences",flush=True)
    seqs=[enc.encode(x) for x in texts];rng=np.random.default_rng(a.seed+1)
    batches=rng.integers(0,len(seqs),(a.steps,a.batch))
    params=init(a.seed,a.dim,a.context,a.layers);m=jax.tree_util.tree_map(jnp.zeros_like,params);v=jax.tree_util.tree_map(jnp.zeros_like,params)
    step,score=functions(a.heads)
    history=[];tokens_seen=0;truncated=0;start=None
    for i,indices in enumerate(batches,1):
        raw=[seqs[j] for j in indices]
        truncated+=sum(len(s)>a.context for s in raw)
        x,y,mask=packed(raw,a.context,a.batch);tokens_seen+=int(mask.sum())
        if i==2:start=time.monotonic()
        params,m,v,loss=step(params,m,v,jnp.int32(i),x,y,mask);loss=float(loss)
        if i==1 or i%25==0 or i==a.steps:
            history.append({"step":i,"loss_nats_per_token":round(loss,5)})
            print(a.mode,"step",i,"loss",round(loss,4),flush=True)
    duration=time.monotonic()-start if start is not None else 0.0
    # First held-out evaluation warms/compiles score; dev result is reported,
    # test timing is measured after warming.
    dev_res=eval_split(params,score,enc,dev,a.context,a.batch)
    test_res=eval_split(params,score,enc,test,a.context,a.batch)
    external_res=eval_split(params,score,enc,json.loads(a.external.read_text()),a.context,a.batch) if a.external else None
    result={"method":a.mode,"device":str(jax.devices()[0]),"jax_version":jax.__version__,"seed":a.seed,
      "steps":a.steps,"batch":a.batch,"context":a.context,"dim":a.dim,"heads":a.heads,"layers":a.layers,
      "model_tokens":N_VOCAB,"params":sum(x.size for x in jax.tree_util.tree_leaves(params)),"train_seconds_excluding_first_step":round(duration,3),
      "training_texts_drawn":a.steps*a.batch,"training_tokens_scored":tokens_seen,"training_examples_truncated":truncated,
      "history":history,"dev":dev_res,"test":test_res,"external":external_res}
    # Save parameters in deterministic tree-leaf order; loader reconstructs the tree from the architecture.
    leaves,tree=jax.tree_util.tree_flatten(params)
    np.savez_compressed(a.out/f"{a.mode}-lm-weights.npz",**{f"param_{i:03d}":np.asarray(v) for i,v in enumerate(leaves)})
    result["checkpoint"]=f"{a.mode}-lm-weights.npz"
    (a.out/f"{a.mode}-lm.json").write_text(json.dumps(result,indent=2))
    print(a.mode,"test bpb",{l:v["bpb"] for l,v in test_res.items()},flush=True)
if __name__=="__main__":main()
