import argparse,json,math
from pathlib import Path
from run_sweep import SEEDS,BUDGETS,LANGS,CANDIDATES
p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=a.out
frozen=json.loads((d/"frozen-selection.json").read_text());dev=json.loads((d/"dev-candidates.json").read_text());res=json.loads((d/"per-run-results.json").read_text())
assert len(dev)==len(SEEDS)*len(BUDGETS)*len(CANDIDATES)==140
assert len(res)==2*len(SEEDS)*len(BUDGETS)*4==160
assert len({(r["corpus"],r["budget"],r["method"],r["seed"]) for r in res})==160
for r in res:
    assert r["n"]==(500 if r["corpus"]=="salt_test" else 1000)
    assert r["total"]==sum(r["tokens"].values())
    assert r["target_total"]==sum(r["tokens"][l] for l in LANGS[1:])
    assert math.isclose(r["max_gap"],max(abs(r["ratio"][l]-1) for l in LANGS))
    for l in LANGS:assert math.isclose(r["ratio"][l],r["tokens"][l]/r["tokens"]["eng"])
    if r["method"]=="adaptive":assert r["alpha"]==frozen[str(r["budget"])]["selected_alpha"]
if (d/"lm-per-run.json").exists():
    lm=json.loads((d/"lm-per-run.json").read_text());assert len(lm)==20
    assert len({(r["seed"],r["method"]) for r in lm})==20
    assert len({(r["params"],r["steps"],r["batch"],r["context"],r["dim"],r["heads"],r["layers"],r["model_tokens"]) for r in lm})==1
    assert all(r["external"] and all(v["sentences"]==1000 for v in r["external"].values()) for r in lm)
    for seed in SEEDS:
        same=[r for r in lm if r["seed"]==seed]
        assert len({r["training_texts_drawn"] for r in same})==1
print("PASS: 140 validation rows, 160 held-out rows, committed selection and metric invariants; LM if present.")
