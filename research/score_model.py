"""Score arbitrary text using the saved tiny LM and matching byte-BPE tokenizer."""
import argparse,json,math
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from paritybpe import BPE
from train_tiny_lm import init,functions,packed,MODES
p=argparse.ArgumentParser();p.add_argument("--model",choices=MODES,default="parity");p.add_argument("--out",type=Path,default=Path("dist/research"));p.add_argument("text");a=p.parse_args()
meta=json.loads((a.out/f"{a.model}-lm.json").read_text())
codec=BPE(json.loads((a.out/f"{a.model}.json").read_text())["merges"])
template=init(meta["seed"],meta["dim"],meta["context"],meta["layers"])
leaves,tree=jax.tree_util.tree_flatten(template)
with np.load(a.out/meta["checkpoint"],allow_pickle=False) as checkpoint:
    weights=[jnp.asarray(checkpoint[f"param_{i:03d}"]) for i in range(len(leaves))]
    assert all(x.shape==y.shape for x,y in zip(leaves,weights))
params=jax.tree_util.tree_unflatten(tree,weights)
_,score=functions(meta["heads"]);ids=codec.encode(a.text)
if not ids:raise SystemExit("Enter nonempty text")
chunks=[ids[i:i+meta["context"]] for i in range(0,len(ids),meta["context"])]
s,n=score(params,*packed(chunks,meta["context"]));nll=float(s)
print(json.dumps({"model":a.model,"tokens":int(n),"utf8_bytes":len(a.text.encode()),"bits_per_byte":nll/math.log(2)/len(a.text.encode()),"note":"Tiny next-token research model; not a downstream quality or chatbot score."},indent=2))
