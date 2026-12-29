"""Train on fixed, seeded SALT v1.1 subset; score on untouched official dev/test splits."""
import argparse, csv, hashlib, json, random, statistics, time
from pathlib import Path
import numpy as np
from paritybpe import BPE, LANGS, train

MODES=("pooled","balanced","parity")
def rows(path):
    result=[]
    for line in path.read_text().splitlines():
        text=json.loads(line)["text"]
        if all(isinstance(text.get(l),str) and text[l].strip() for l in LANGS):
            result.append({l:text[l] for l in LANGS})
    return result

def summary(vals, seed=17):
    # Bootstrap paired-sentence mean ratio, conditional on this fixed hold-out.
    a=np.array(vals,dtype=float);rng=np.random.default_rng(seed)
    draws=rng.choice(a,(1000,len(a)),replace=True).mean(axis=1)
    return [round(float(v),4) for v in [a.mean(),np.median(a),*np.quantile(draws,[.025,.975])]]

def evaluate(encoder,samples):
    lens={l:[] for l in LANGS}; words={l:0 for l in LANGS};by={l:0 for l in LANGS};characters={l:0 for l in LANGS}
    for row in samples:
        for l in LANGS:
            s=row[l]; ids=encoder.encode(s)
            if encoder.decode(ids)!=s:raise AssertionError((l,s))
            lens[l].append(len(ids)); words[l]+=len(s.split());by[l]+=len(s.encode());characters[l]+=len(s)
    return summary_from_lengths(lens,words,by,characters)

def summary_from_lengths(lens,words,by,characters):
    en=sum(lens["eng"])
    stats={}
    for l in LANGS:
        n=sum(lens[l]);ratios=[v/e for v,e in zip(lens[l],lens["eng"]) if e]
        avg,med,lo,hi=summary(ratios)
        stats[l]={"sentences":len(lens[l]),"tokens":n,"mean_tokens":round(n/len(lens[l]),4),
            "tokens_per_word":round(n/words[l],4),"tokens_per_byte":round(n/by[l],4),
            "ratio_to_english":round(n/en,4),"mean_paired_ratio":avg,"median_paired_ratio":med,
            "paired_mean_ci95":[lo,hi],"bytes":by[l],"chars":characters[l]}
    return stats

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,default=Path("dist/research"));p.add_argument("--sample",type=int,default=6000);p.add_argument("--vocab",type=int,default=1024);p.add_argument("--seed",type=int,default=42);p.add_argument("--mode",choices=MODES);p.add_argument("--reuse",action="store_true");a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    train_rows=rows(a.data/"train.jsonl");dev=rows(a.data/"dev.jsonl");test=rows(a.data/"test.jsonl")
    sample=random.Random(a.seed).sample(train_rows,min(len(train_rows),a.sample))
    modes=[a.mode] if a.mode else MODES
    for mode in modes:
        start=time.monotonic();path=a.out/f"{mode}.json"
        if a.reuse:
            enc=BPE(json.loads(path.read_text())["merges"])
        else:
            enc=train(sample,mode,a.vocab,verbose=True);enc.save(path,mode)
        result={"method":mode,"actual_vocab":len(enc.vocab),"requested_vocab":a.vocab,"train_sample":len(sample),
            "train_available":len(train_rows),"seed":a.seed,"dataset_revision":(a.data/"archive-revision.txt").read_text().strip(),
            "source":"https://github.com/SunbirdAI/salt-data-archive","split":"v1.1","language_codes":LANGS,
            "dev":evaluate(enc,dev),"test":evaluate(enc,test)}
        (a.out/f"{mode}-metrics.json").write_text(json.dumps(result,indent=2))
        print(mode,"elapsed",round(time.monotonic()-start,2),"test",{l:result["test"][l]["ratio_to_english"] for l in LANGS},flush=True)
    print("Complete",flush=True)
if __name__=="__main__":main()
