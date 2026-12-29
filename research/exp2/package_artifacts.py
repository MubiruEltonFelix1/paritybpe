import json, zipfile, argparse
from pathlib import Path
from run_sweep import SEEDS,CANDIDATES,key
p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
with zipfile.ZipFile(a.out/"sweep-vocabularies.zip","w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for s in SEEDS:
  for m,k in CANDIDATES:
   f=a.work/f"{s}-{key(m,k)}.json";z.write(f,f.name)
for s in SEEDS:
 with zipfile.ZipFile(a.out/f"model-seed-{s}.zip","w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  d=a.work/f"lm-{s}"
  for mode in ["pooled","balanced","parity","fairmax"]:
   for name in [f"{mode}.json",f"{mode}-lm.json",f"{mode}-lm-weights.npz"]:
    f=d/name;z.write(f,name)
for f in a.out.glob("*.zip"):
 with zipfile.ZipFile(f) as z:assert z.testzip() is None;print(f.name,len(z.namelist()),f.stat().st_size)
