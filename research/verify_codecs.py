import json,tempfile,subprocess,sys
from pathlib import Path
from paritybpe import BPE,LANGS
from run_benchmark import rows
root=Path("dist/research")
source=rows(Path(sys.argv[1])/"test.jsonl")[:20]
texts=[r[l] for r in source for l in LANGS]+["","ŋŋenda  ku ssomero","👋🏾\nLuganda","a\t b","a\u001cb\u0085c\ufeffd"]
out={}
for path in ["pooled","balanced","parity","budget4096/pooled","budget4096/balanced","budget4096/parity"]:
 model=BPE(json.loads((root/f"{path}.json").read_text())["merges"])
 out[path]=[{"text":t,"ids":model.encode(t)} for t in texts]
with tempfile.NamedTemporaryFile(mode="w",suffix=".json",delete=True) as f:
 json.dump(out,f);f.flush();subprocess.run(["node","research/verify_codecs.mjs",f.name],check=True)
