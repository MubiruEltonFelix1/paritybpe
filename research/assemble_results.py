import argparse,json,csv
from pathlib import Path
from run_benchmark import summary_from_lengths,MODES
from paritybpe import LANGS
p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,default=Path("dist/research"));a=p.parse_args()
methods={}
for name in ("cl100k_base","o200k_base"):
    ref=json.loads((a.data/f"{name}-lengths.json").read_text());metrics={}
    for split,d in ref["splits"].items():
        metrics[split]=summary_from_lengths(*[{l:d[l][k] for l in LANGS} for k in ("lengths","words","bytes","chars")])
    methods[name]={"type":"reference","actual_vocab":ref["vocab"],**metrics}
for name in MODES:
    rec=json.loads((a.out/f"{name}-metrics.json").read_text());methods[name]={"type":"trained",**rec}
data={"title":"ParityBPE pilot (SALT v1.1)","data_source":"SunbirdAI/salt-data-archive (CC BY-SA 4.0)","revision":methods["pooled"]["dataset_revision"],"train_sample":methods["pooled"]["train_sample"],"train_available":methods["pooled"]["train_available"],"train_seed":methods["pooled"]["seed"],"test_sentences":methods["pooled"]["test"]["eng"]["sentences"],"dev_sentences":methods["pooled"]["dev"]["eng"]["sentences"],"methods":methods}
(a.out/"benchmark.json").write_text(json.dumps(data,indent=2))
with (a.out/"benchmark.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["method","split","language","vocab","sentences","tokens","mean_tokens","tokens_per_word","tokens_per_byte","ratio_to_english","mean_paired_ratio","median_paired_ratio","paired_mean_ci95_lo","paired_mean_ci95_hi"])
    for method,r in methods.items():
      for split in ["dev","test"]:
       for l,v in r[split].items():
        w.writerow([method,split,l,r["actual_vocab"],*[v[k] for k in ["sentences","tokens","mean_tokens","tokens_per_word","tokens_per_byte","ratio_to_english","mean_paired_ratio","median_paired_ratio"]],*v["paired_mean_ci95"]])
print("Test ratios:",{m:{l:d["test"][l]["ratio_to_english"] for l in LANGS} for m,d in methods.items()})
