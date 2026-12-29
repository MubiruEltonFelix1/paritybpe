"""Run a pre-specified multi-seed tokenizer comparison in three chronological stages."""
from __future__ import annotations
import sys,json,random,subprocess,argparse,concurrent.futures,hashlib,re,unicodedata,statistics,math,time
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paritybpe import BPE, LANGS, pieces, train
from run_benchmark import rows
SEEDS=[11,23,37,53,71];BUDGETS=[1024,2048,4096,8192];ALPHAS=[.5,1.,2.,4.]
CANDIDATES=[("pooled",0.),("balanced",0.),("fairmax",0.)]+[("adaptive",a) for a in ALPHAS]
def key(m,a):return m+("_"+str(a).replace(".","p") if m=="adaptive" else "")
def write_words(sample,p):
    counts={}
    for row in sample:
        for j,l in enumerate(LANGS):
            for word in pieces(row[l]):counts.setdefault(word,[0]*4)[j]+=1
    with p.open("w") as f:
        for w,cs in counts.items():f.write(" ".join(map(str,[len(w),*w,*cs]))+"\n")
def training_task(args):
    work,binpath,seed,m,a=args;work=Path(work);f=work/f"{seed}-{key(m,a)}.json"
    if f.exists():
        v=json.loads(f.read_text());assert len(v["merges"])==8192-256;return str(f)
    start=time.monotonic()
    r=subprocess.run([binpath,str(work/f"words-{seed}.txt"),m,str(a),"8192"],check=True,text=True,capture_output=True)
    merges=[list(map(int,line.split())) for line in r.stdout.splitlines()]
    if len(merges)!=8192-256:raise RuntimeError(f"{seed} {m} ended before budget: {len(merges)}")
    f.write_text(json.dumps({"seed":seed,"method":m,"alpha":a,"merges":merges,"seconds":round(time.monotonic()-start,3)},separators=(",",":")))
    return str(f)
def normalize(s):
    return " ".join(re.sub(r"[^\w\s]"," ",unicodedata.normalize("NFKC",s).casefold()).split())
def external(data,work):
    import pandas as pd
    path=work/"mptc.xlsx";meta=json.loads((work/"mptc-meta.json").read_text())["data"]["latestVersion"]
    actual_md5=hashlib.md5(path.read_bytes()).hexdigest();official=meta["files"][0]["dataFile"]["checksum"]["value"];assert actual_md5==official
    table=pd.read_excel(path,sheet_name="Sheet1",dtype=str);cols=dict(zip(LANGS,["English Sentence","Luganda Translation","Runyakore Translation","Acoli Translation"]))
    all_salt=[v for split in ["train","dev","test"] for v in rows(data/f"{split}.jsonl")]
    known={l:{normalize(v[l]) for v in all_salt} for l in LANGS}
    out=[];seen=set();neg=dup=missing=0
    for _,r in table.iterrows():
        if any(pd.isna(r[c]) or not str(r[c]).strip() for c in cols.values()):missing+=1;continue
        rec={l:str(r[c]).strip() for l,c in cols.items()};ids={l:normalize(rec[l]) for l in LANGS}
        if any(not ids[l] or ids[l] in known[l] for l in LANGS):neg+=1;continue
        if ids["eng"] in seen:dup+=1;continue
        seen.add(ids["eng"]);out.append(rec)
    sample=random.Random(2027).sample(out,min(1000,len(out)));assert len(sample)>=100
    (work/"mptc-eval.json").write_text(json.dumps(sample,ensure_ascii=False))
    report={"source":"https://doi.org/10.7910/DVN/BEROE0","version":"1.0","file_id":7648900,"license":"CC BY 4.0","md5":actual_md5,"rows_in_workbook":len(table),"missing":missing,"excluded_any_language_normalized_overlap":neg,"deduplicated_english":dup,"remaining":len(out),"sample_size":len(sample),"sample_seed":2027,"selection":"normalized exact-string dedup against every SALT split; semantic overlap not ruled out","language_note":"Runyankore translation column mapped to SALT Runyankole (nyn)"}
    (work/"external-manifest.json").write_text(json.dumps(report,indent=2));return report
def metrics(seq,examples):
    enc=BPE(seq); totals={l:0 for l in LANGS}; words={l:0 for l in LANGS};bytes_={l:0 for l in LANGS}
    for row in examples:
        for l in LANGS:
            t=row[l];ids=enc.encode(t);totals[l]+=len(ids);words[l]+=len(t.split());bytes_[l]+=len(t.encode())
    ref=totals["eng"];ratios={l:totals[l]/ref for l in LANGS}
    n=len(LANGS);sum_=sum(totals.values());vals=list(totals.values())
    return {"n":len(examples),"tokens":totals,"ratio":ratios,"total":sum_,"target_total":sum(totals[l] for l in LANGS[1:]),"max_gap":max(abs(ratios[l]-1) for l in LANGS),"gini":sum(abs(x-y) for x in vals for y in vals)/(2*n*sum_),"fertility":{l:totals[l]/words[l] for l in LANGS},"tokens_per_byte":{l:totals[l]/bytes_[l] for l in LANGS}}
def eval_dev_task(args):
    file,dev=args;obj=json.loads(Path(file).read_text());result=[]
    for b in BUDGETS:
        result.append({"seed":obj["seed"],"method":obj["method"],"alpha":obj["alpha"],"budget":b,**metrics(obj["merges"][:b-256],dev)})
    return result
def test_task(args):
    work,m,a,seed,b,splits=args; obj=json.loads((Path(work)/f"{seed}-{key(m,a)}.json").read_text());seq=obj["merges"][:b-256]
    return [{"seed":seed,"method":m,"alpha":a,"budget":b,"corpus":name,**metrics(seq,sample)} for name,sample in splits]
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6);p.add_argument("--prepare-only",action="store_true");p.add_argument("--verify",action="store_true");a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    train_rows=rows(a.data/"train.jsonl")
    if a.verify:
        # Same original pilot sample and scoring as Python; compare exact learned sequence.
        sample=random.Random(42).sample(train_rows,6000);f=a.work/"verify-words.txt";write_words(sample,f)
        for m,alt,alpha in [("pooled","pooled",0),("balanced","balanced",0),("adaptive","parity",2)]:
            raw=subprocess.run([str(a.work/"fast_bpe"),str(f),m,str(alpha),"1024"],check=True,text=True,capture_output=True).stdout
            merges=[list(map(int,l.split())) for l in raw.splitlines()];reference=json.loads(Path("dist/research",alt+".json").read_text())["merges"]
            assert merges==reference,(m,"C++ does not match Python pilot")
        print("Exact C++ parity with all three pilot 1K merge files.",flush=True)
    for seed in SEEDS:
        f=a.work/f"words-{seed}.txt"
        if not f.exists():write_words(random.Random(seed).sample(train_rows,6000),f)
    ext=external(a.data,a.work)
    print("External dataset:",ext,flush=True)
    if a.prepare_only:return
    # STAGE 1: fit all candidates without using test/external for scoring.
    jobs=[(str(a.work),str(a.work/"fast_bpe"),s,m,alpha) for s in SEEDS for m,alpha in CANDIDATES]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        fs=[ex.submit(training_task,j) for j in jobs];done=[]
        for f in concurrent.futures.as_completed(fs):
            done.append(f.result());print("TRAIN",len(done),"/",len(jobs),Path(done[-1]).name,flush=True)
    # STAGE 2: score only on development data and freeze alpha by budget.
    dev=rows(a.data/"dev.jsonl")
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        records=[v for group in ex.map(eval_dev_task,[(f,dev) for f in sorted(done)]) for v in group]
    lookup={(v["seed"],v["budget"],v["method"],v["alpha"]):v for v in records}
    choices={}
    for b in BUDGETS:
        objectives={}
        for alpha in ALPHAS:
            vals=[]
            for seed in SEEDS:
                c=lookup[(seed,b,"adaptive",alpha)];base=lookup[(seed,b,"pooled",0.)]
                vals.append(c["max_gap"]+max(0,c["target_total"]/base["target_total"]-1)+max(0,c["total"]/base["total"]-1))
            objectives[str(alpha)]=statistics.mean(vals)
        best=min(ALPHAS,key=lambda al:(objectives[str(al)],al))
        choices[str(b)]={"selected_alpha":best,"dev_objectives":objectives}
    (a.out/"dev-candidates.json").write_text(json.dumps(records,indent=2));(a.out/"frozen-selection.json").write_text(json.dumps(choices,indent=2))
    print("FROZEN",choices,flush=True)
    # STAGE 3: score selected models only. Never select on test/external.
    test=rows(a.data/"test.jsonl");extrows=json.loads((a.work/"mptc-eval.json").read_text())
    splits=[("salt_test",test),("mptc_external",extrows)]
    jobs=[(str(a.work),m,choices[str(b)]["selected_alpha"] if m=="adaptive" else 0.,s,b,splits) for s in SEEDS for b in BUDGETS for m in ["pooled","balanced","fairmax","adaptive"]]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        results=[]
        for i,rec in enumerate(ex.map(test_task,jobs),1):
            results.extend(rec)
            if i%8==0:print("EVAL",i,"/",len(jobs),flush=True)
    (a.out/"per-run-results.json").write_text(json.dumps(results,indent=2));(a.out/"external-manifest.json").write_text(json.dumps(ext,indent=2))
    # Persist 1K vocabulary per method/seed for matched LM runs.
    for seed in SEEDS:
        q=a.work/f"lm-{seed}";q.mkdir(exist_ok=True)
        for m in ["pooled","balanced","fairmax","adaptive"]:
            alpha=choices["1024"]["selected_alpha"] if m=="adaptive" else 0.
            obj=json.loads((a.work/f"{seed}-{key(m,alpha)}.json").read_text());outmode="parity" if m=="adaptive" else m
            BPE(obj["merges"][:768]).save(q/f"{outmode}.json",outmode)
    print("TOKEN SWEEP COMPLETE",len(results),"records",flush=True)
if __name__=="__main__":main()
