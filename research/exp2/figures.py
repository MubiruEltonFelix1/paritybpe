import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
x=json.loads((a.out/"summary.json").read_text());rows=x["tokenizer"];index={(r["corpus"],r["budget"],r["method"]):r for r in rows}
budgets=[1024,2048,4096,8192];methods=["balanced","fairmax","adaptive"];colors=["#708090","#177c70","#e19736"];labels=["Balanced","Fair-max (ACL 2026)","Adaptive ParityBPE"]
fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained",facecolor="#f7faf8")
for col,(corpus,title) in enumerate([("salt_test","SALT replication"),("mptc_external","MPTC external")]):
 for m,c,label in zip(methods,colors,labels):
  rs=[index[corpus,b,m] for b in budgets];ax=axes[0,col];v=[r["gap_improvement_pp"]["mean"] for r in rs];lo=[r["gap_improvement_pp"]["lo"] for r in rs];hi=[r["gap_improvement_pp"]["hi"] for r in rs]
  ax.plot(range(4),v,"o-",c=c,label=label);ax.fill_between(range(4),lo,hi,color=c,alpha=.12)
  ax=axes[1,col];v=[r["target_total_delta"]["mean"] for r in rs];lo=[r["target_total_delta"]["lo"] for r in rs];hi=[r["target_total_delta"]["hi"] for r in rs]
  ax.plot(range(4),v,"o-",c=c,label=label);ax.fill_between(range(4),lo,hi,color=c,alpha=.12)
 axes[0,col].set_title(title,fontweight="bold")
 for ax in axes[:,col]:
  ax.axhline(0,color="#35433a",lw=.8);ax.set_xticks(range(4),["1K","2K","4K","8K"]);ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.2)
 axes[1,col].set_xlabel("Learned vocabulary")
axes[0,0].set_ylabel("Parity gap reduction (pp) ↑ better");axes[1,0].set_ylabel("Non-English token delta ↓ better")
axes[0,1].legend(loc="best",fontsize=8);fig.suptitle("Parity is not the same as absolute savings",fontsize=17,fontweight="bold")
fig.savefig(a.out/"parity-vs-cost.svg",format="svg",metadata={"Date":None})
plt.close(fig)
if x.get("lm"):
 fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout="constrained",facecolor="#f7faf8")
 for ax,corpus,title in zip(axes,["salt_test","mptc_external"],["SALT replication","MPTC external"]):
  rec=[r for r in x["lm"] if r["corpus"]==corpus and r["method"]!="pooled"]
  for i,(r,c,label) in enumerate(zip(rec,colors,labels)):
   d=r["delta"];ax.errorbar(d["mean"],i,xerr=[[d["mean"]-d["lo"]],[d["hi"]-d["mean"]]],fmt="o",c=c,capsize=4,label=label)
  ax.axvline(0,color="#35433a",lw=1);ax.set_title(title);ax.set_yticks(range(3),labels);ax.set_xlabel("BPB change vs pooled (lower is better)");ax.grid(axis="x",alpha=.2);ax.spines[["top","right"]].set_visible(False)
 fig.suptitle("Tiny model validation: paired differences across five seeds",fontweight="bold")
 fig.savefig(a.out/"lm-differences.svg",format="svg",metadata={"Date":None})
