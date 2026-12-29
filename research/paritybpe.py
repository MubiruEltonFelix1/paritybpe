"""Small audited byte BPE: pooled, normalized, and adaptive parity-weighted."""
from collections import Counter, defaultdict
import re, json
from pathlib import Path

LANGS = ("eng","lug","nyn","ach")
WORDS = re.compile(r"\s+|[^\s]+")
def pieces(text):
    return [tuple(s.encode("utf-8")) for s in WORDS.findall(text)]
def pair_counts(word):
    return Counter(zip(word,word[1:]))
def merge_pair(word, pair, new):
    out=[]; i=0
    while i<len(word):
        if i+1<len(word) and (word[i],word[i+1])==pair:
            out.append(new); i+=2
        else:
            out.append(word[i]); i+=1
    return tuple(out)

class BPE:
    def __init__(self, merges):
        self.merges=[tuple(m) for m in merges]
        self.order={p:i for i,p in enumerate(self.merges)}
        self.vocab=[bytes([b]) for b in range(256)]
        for a,b in self.merges:self.vocab.append(self.vocab[a]+self.vocab[b])
    def encode(self,text):
        out=[]
        for p in pieces(text):
            while len(p)>1:
                viable=[(self.order[pair],pair) for pair in zip(p,p[1:]) if pair in self.order]
                if not viable:break
                rank,pair=min(viable);p=merge_pair(p,pair,256+rank)
            out.extend(p)
        return out
    def decode(self,ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8")
    def save(self,path,mode):
        Path(path).write_text(json.dumps({"mode":mode,"vocab_size":len(self.vocab),"base":"UTF-8 bytes","pretok":"unicode whitespace/non-whitespace chunks","merges":self.merges},separators=(",",":")))

def train(rows, mode, size=1024, alpha=2.0, verbose=False):
    """Identical training rows, pretokenization and vocab budget. Weights change only merge scoring."""
    if mode not in {"pooled","balanced","parity"}:raise ValueError(mode)
    if size<256:raise ValueError("size must be >=256")
    counts={}
    for row in rows:
        for j,lang in enumerate(LANGS):
            for p in pieces(row[lang]):
                counts.setdefault(p,[0,0,0,0])[j]+=1
    words=list(counts)
    weights=[counts[w] for w in words]
    totals=[sum(len(w)*c[j] for w,c in counts.items()) for j in range(4)]
    initial=totals.copy()
    pop={}; postings={}
    def update(pair,idx,sign,mult):
        if sign>0:
            if pair not in pop:pop[pair]=[0,0,0,0];postings[pair]=set()
            postings[pair].add(idx)
        else:
            postings[pair].discard(idx)
        arr=pop[pair];c=weights[idx]
        for j in range(4):arr[j]+=sign*mult*c[j]
        if not postings[pair]: del pop[pair];del postings[pair]
    for i,w in enumerate(words):
        for p,k in pair_counts(w).items():update(p,i,1,k)
    merges=[]
    for k in range(256,size):
        if not pop:break
        if mode=="pooled": wts=[1]*4
        else:
            base=[1/max(n,1) for n in initial]
            if mode=="balanced":wts=base
            else:
                # All aligned groups have equal number of sentences. Apply an adaptive
                # boost proportional to squared actual train-token count relative to
                # the lowest-count group; cap weights to keep updates bounded.
                low=max(1,min(totals))
                wts=[b*min(9,(t/low)**alpha) for b,t in zip(base,totals)]
        x,y,z,t=wts
        # Deterministic tie break via smaller token IDs.
        p=max(pop,key=lambda p:(pop[p][0]*x+pop[p][1]*y+pop[p][2]*z+pop[p][3]*t,-p[0],-p[1]))
        impacted=list(postings[p])
        for i in impacted:
            old=words[i]
            changed=merge_pair(old,p,k)
            n=len(old)-len(changed)
            if not n:continue
            for j in range(4):totals[j]-=n*weights[i][j]
            for pair,mult in pair_counts(old).items():update(pair,i,-1,mult)
            words[i]=changed
            for pair,mult in pair_counts(changed).items():update(pair,i,1,mult)
        merges.append(p)
        if verbose and (len(merges)%128==0 or k==size-1):print(mode,k+1,"train tokens",totals,flush=True)
    return BPE(merges)
