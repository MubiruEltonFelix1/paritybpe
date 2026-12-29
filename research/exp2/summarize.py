"""Paired five-seed estimates (t interval, df=4) and machine-readable tables."""
import argparse, json, csv, math, statistics
from pathlib import Path
from run_sweep import SEEDS,BUDGETS,LANGS
METHODS=["pooled","balanced","fairmax","adaptive"]
T=2.7764451051977987
def ci(x):
    if len(x)!=len(SEEDS):raise ValueError("Incomplete seed set")
    mu=statistics.mean(x);half=T*statistics.stdev(x)/math.sqrt(len(x))
    return {"mean":mu,"lo":mu-half,"hi":mu+half,"n":len(x)}
def report(out):
    rows=json.loads((out/"per-run-results.json").read_text());idx={(r["corpus"],r["budget"],r["seed"],r["method"]):r for r in rows}
    summaries=[]
    for corpus in ["salt_test","mptc_external"]:
        for b in BUDGETS:
            base=[idx[(corpus,b,s,"pooled")] for s in SEEDS]
            for m in METHODS:
                rr=[idx[(corpus,b,s,m)] for s in SEEDS]
                result={"corpus":corpus,"budget":b,"method":m,"alpha":rr[0]["alpha"],"n_sentences":rr[0]["n"],
                    "max_gap_pp":ci([r["max_gap"]*100 for r in rr]),"gini":ci([r["gini"] for r in rr]),"total":ci([r["total"] for r in rr]),"target_total":ci([r["target_total"] for r in rr])}
                result["gap_improvement_pp"]=ci([(a["max_gap"]-r["max_gap"])*100 for a,r in zip(base,rr)])
                result["relative_gap_improvement_pct"]=ci([100*(a["max_gap"]-r["max_gap"])/a["max_gap"] if a["max_gap"] else 0 for a,r in zip(base,rr)])
                for metric in ["total","target_total"]:
                    result[metric+"_delta"]=ci([r[metric]-a[metric] for a,r in zip(base,rr)])
                result["language"]={l:{"tokens":ci([r["tokens"][l] for r in rr]),"ratio":ci([r["ratio"][l] for r in rr]),"delta":ci([r["tokens"][l]-a["tokens"][l] for a,r in zip(base,rr)]),"fertility":ci([r["fertility"][l] for r in rr]),"tokens_per_byte":ci([r["tokens_per_byte"][l] for r in rr])} for l in LANGS}
                summaries.append(result)
    return summaries
def lm_summary(out):
    if not (out/"lm-per-run.json").exists():return None
    rows=json.loads((out/"lm-per-run.json").read_text());idx={(r["seed"],r["method"]):r for r in rows}
    base=[idx[(s,"pooled")] for s in SEEDS];out=[]
    for split in ["test","external"]:
        if not all(r.get(split) for r in rows):continue
        def overall(r):return sum(v["nll_nats"] for v in r[split].values())/(math.log(2)*sum(v["bytes"] for v in r[split].values()))
        for m in METHODS:
            rr=[idx[(s,m)] for s in SEEDS]
            out.append({"corpus":"salt_test" if split=="test" else "mptc_external","method":m,"bpb":ci([overall(r) for r in rr]),"delta":ci([overall(r)-overall(b) for r,b in zip(rr,base)]),"language":{l:{"bpb":ci([r[split][l]["bpb"] for r in rr]),"delta":ci([r[split][l]["bpb"]-b[split][l]["bpb"] for r,b in zip(rr,base)])} for l in LANGS}})
    return out
def fmt(x,dec=2):return f'{x["mean"]:.{dec}f} [{x["lo"]:.{dec}f}, {x["hi"]:.{dec}f}]'
def markdown(out,summary,lms):
    selection=json.loads((out/"frozen-selection.json").read_text());ext=json.loads((out/"external-manifest.json").read_text())
    lines=["# Experiment 002 — Multi-seed validation", "", "**Design:** Five paired training seeds (11, 23, 37, 53, 71), same 6,000 aligned SALT training rows per method/seed, 1K–8K vocabularies. Adaptive alpha selected on the SALT development split before the test evaluations. 35 fitted merge trajectories; 80 selected seed/method/budget combinations evaluated on each of two corpora.","","**External check:** 1,000 aligned sentences from Makerere's Multilingual Parallel Text Corpora (MPTC, DOI 10.7910/DVN/BEROE0, CC BY 4.0), excluding normalized exact-string overlap in any selected language with every SALT split. 5,065 rows read, 34 overlap exclusions and 13 duplicates removed, 5,018 eligible. Fixed sample seed 2027. This reduces exact overlap, but cannot establish semantic or source independence.","","**Uncertainty:** For each metric, brackets contain a paired-seed Student-t 95% interval (df=4), conditional on the fixed evaluation corpus. Small sample, no correction for multiple comparisons; these are exploratory intervals, not language-population confidence bounds.","","## Validation-only alpha selection","","| Budget | Selected alpha |","|---:|---:|"]
    for b,v in selection.items():lines.append(f'| {b} | {v["selected_alpha"]} |')
    for corpus,label in [("salt_test","SALT test (replication)"),("mptc_external","MPTC external")]:
        lines += ["",f"## {label}","","Max gap: worst absolute deviation from 1:1 relative token counts, in percentage points (lower is better). Gap reduction is positive when closer to parity. Signed token deltas are method − pooled; negative means fewer tokens.","","| Budget | Method | Max gap pp | Gap reduction pp | Non-English token delta | All-language token delta |","|---:|:---|---:|---:|---:|---:|"]
        for r in summary:
            if r["corpus"]!=corpus:continue
            lines.append(f'| {r["budget"]} | {r["method"]} | {fmt(r["max_gap_pp"])} | {fmt(r["gap_improvement_pp"])} | {fmt(r["target_total_delta"],1)} | {fmt(r["total_delta"],1)} |')
        lines += ["","### Signed per-language differences (adaptive vs pooled)","","| Budget | English | Luganda | Runyankole | Acholi |","|---:|---:|---:|---:|---:|"]
        for r in summary:
            if r["corpus"]==corpus and r["method"]=="adaptive":lines.append("| "+str(r["budget"])+" | "+" | ".join(fmt(r["language"][l]["delta"],1) for l in LANGS)+" |")
    lines += ["","## Tiny model quality (1K vocabulary only)",""]
    if lms:
        lines += ["89,184 parameters, same 250 steps and raw sentence indices per seed, four methods × five seeds. BPB is byte-weighted across languages (lower is better). Signed differences are method minus pooled.","","| Method | BPB | Paired BPB delta | English | Luganda | Runyankole | Acholi |","|:---|---:|---:|---:|---:|---:|---:|"]
        for r in lms:lines.append(f'| {r["corpus"]} / {r["method"]} | {fmt(r["bpb"],3)} | {fmt(r["delta"],3)} | '+' | '.join(fmt(r["language"][l]["bpb"],3) for l in LANGS)+" |")
    else:lines.append("Model runs not yet complete.")
    lines+=["","## Scope and citation","","Fair-max baseline adapts the published rule by Foroutan et al. (ACL 2026), [Parity-Aware Byte-Pair Encoding](https://aclanthology.org/2026.acl-long.342/), to one aligned training corpus and this study's common pretokenizer. It is not an exact reproduction of their full training system. The soft weighting studied here is a different heuristic; parity-aware BPE itself is prior work.","","SALT test performance was already observed in the first pilot; use MPTC for the external check. Results do not establish downstream supervised accuracy, general model quality, or production cost savings. No raw dataset is included."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    summaries=report(a.out);lms=lm_summary(a.out)
    (a.out/"summary.json").write_text(json.dumps({"tokenizer":summaries,"lm":lms},indent=2))
    markdown(a.out,summaries,lms)
    with (a.out/"tokenizer-results.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["corpus","budget","method","alpha","seed","n","max_gap","gini","total_tokens","non_english_tokens",*[f"{l}_{k}" for l in LANGS for k in ["tokens","ratio","fertility","tokens_per_byte"]]])
        for r in json.loads((a.out/"per-run-results.json").read_text()):
            w.writerow([r[k] for k in ["corpus","budget","method","alpha","seed","n","max_gap","gini","total","target_total"]]+[r[k][l] for l in LANGS for k in ["tokens","ratio","fertility","tokens_per_byte"]])
    print("Summaries:",len(summaries),"tokenizer conditions;",len(lms or []),"LM conditions")
if __name__=="__main__":main()
