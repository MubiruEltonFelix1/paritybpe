import csv,json
from pathlib import Path
d=Path("dist/research")
all_data={"pilot_1024":json.loads((d/"benchmark.json").read_text()),"exploratory_4096":json.loads((d/"budget4096/benchmark.json").read_text()),"tiny_model_1024":{m:json.loads((d/f"{m}-lm.json").read_text()) for m in ["pooled","balanced","parity"]}}
(d/"benchmark-all.json").write_text(json.dumps(all_data,indent=2))
with (d/"benchmark-all.csv").open("w",newline="") as f:
 w=csv.writer(f)
 for i,(budget,file) in enumerate([(1024,d/"benchmark.csv"),(4096,d/"budget4096/benchmark.csv")]):
    with file.open() as src:
     reader=csv.reader(src);header=next(reader)
     if not i:w.writerow(["learned_budget",*header])
     for row in reader:w.writerow([budget,*row])
print("Combined benchmark and model metrics")
