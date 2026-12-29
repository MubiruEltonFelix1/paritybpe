const $=id=>document.getElementById(id);
const LANGS=["eng","lug","nyn","ach"];
const METHODS=["cl100k_base","o200k_base","pooled","balanced","parity"];
const LABELS={cl100k_base:"cl100k_base",o200k_base:"o200k_base",pooled:"Pooled BPE",balanced:"Balanced BPE",parity:"ParityBPE"};
const COLORS={pooled:"#bce7ce",balanced:"#edce8a",parity:"#f3b45e"};
const nf=new Intl.NumberFormat("en-US");
const fmt=n=>nf.format(n);
let results={};
async function json(path){const r=await fetch(path);if(!r.ok)throw Error(path+" "+r.status);return r.json();}
function cell(tag,text,cls){const x=document.createElement(tag);x.textContent=text;if(cls)x.className=cls;return x}
function drawBenchmark(){
 const budget=$("res-budget").value,split=$("res-split").value,k=$("res-metric").value,d=results[budget];if(!d)return;
 const tb=$("benchmark-table").querySelector("tbody"),max=Math.max(...METHODS.flatMap(m=>LANGS.map(l=>d.methods[m][split][l][k])));tb.replaceChildren();
 for(const m of METHODS){
  const rec=d.methods[m],row=document.createElement("tr");if(m==="parity")row.className="highlight";
  const label=cell("td",LABELS[m]);label.append(cell("small",fmt(rec.actual_vocab)+" vocabulary entries", "vocab-tag"));row.append(label);
  for(const l of LANGS){
   const v=rec[split][l][k],c=cell("td",v.toFixed(k==="tokens_per_byte"?3:2)+(k==="ratio_to_english"?"×":""),k==="ratio_to_english"?(Math.abs(v-1)>.2?"ratio-far":"ratio-near"):"");
   if(k==="ratio_to_english"){c.append(cell("small",fmt(rec[split][l].tokens)+" tokens"));c.title="Aggregate token ratio. Paired mean ratio: "+rec[split][l].mean_paired_ratio.toFixed(2)+"; bootstrap 95% CI "+rec[split][l].paired_mean_ci95.map(x=>x.toFixed(2)).join("–");}
   const track=cell("div","","bar-track"),bar=cell("div","","bar-cell"+(l==="eng"?" en-cell":""));bar.style.width=100*v/max+"%";track.append(bar);c.append(track);row.append(c);
  }tb.append(row)
 }
 $("research-note").textContent=k==="ratio_to_english"?"Ratios use total tokens in each language divided by total English tokens for the same aligned split. The smaller line shows absolute totals. Hover for the paired mean and its bootstrap interval. Reference and learned tokenizers have different vocabulary sizes.":"Values use "+split+" split text only. The learned methods share a fixed vocabulary and the same training rows; reference models do not share that vocabulary budget.";
 function maxdev(m){return Math.max(...LANGS.map(l=>Math.abs(d.methods[m].test[l].ratio_to_english-1)))}
 const base=maxdev("pooled"),p=maxdev("parity"),change=base>0?(base-p)/base*100:0;
 $("fair-heading").textContent="PRIMARY OUTCOME · TEST · "+(budget==="1024"?"1K":"4K");$("fair-pooled").textContent=(base*100).toFixed(1)+"%";$("fair-parity").textContent=(p*100).toFixed(1)+"%";
 const total=m=>LANGS.reduce((n,l)=>n+d.methods[m].test[l].tokens,0);
 const delta=total("parity")-total("pooled");
 $("fair-interpret").textContent="At "+fmt(+budget)+" tokens, adaptive weighting "+(change>=0?"reduced":"increased")+" the largest absolute deviation from a 1:1 ratio by "+Math.abs(change).toFixed(1)+"% relative to pooled BPE. Total held-out tokens changed from "+fmt(total("pooled"))+" to "+fmt(total("parity"))+" ("+(delta>0?"+":"")+fmt(delta)+"). The 4K sensitivity run is exploratory; the 1K run was the original pilot.";
}
function svgLoss(rows){
 const ns="http://www.w3.org/2000/svg",svg=document.createElementNS(ns,"svg");
 svg.setAttribute("viewBox","0 0 620 200");svg.setAttribute("role","img");svg.setAttribute("aria-label","Training per-token loss by optimizer step for the three tokenizers");
 const values=rows.flatMap(r=>r.history.map(x=>x.loss_nats_per_token));const ymax=Math.ceil(Math.max(...values)),ymin=Math.floor(Math.min(...values));const xmax=Math.max(...rows.map(r=>r.steps));
 const x=v=>46+v/xmax*553,y=v=>165-(v-ymin)/(Math.max(1,ymax-ymin))*142;
 function el(tag,attrs,t){const e=document.createElementNS(ns,tag);for(const [k,v]of Object.entries(attrs))e.setAttribute(k,v);if(t!==undefined)e.textContent=t;svg.append(e);return e;}
 for(let v=ymin;v<=ymax;v++){el("line",{x1:46,x2:599,y1:y(v),y2:y(v),stroke:"#33423a","stroke-width":"1"});el("text",{x:37,y:y(v)+4,fill:"#a0ada4","text-anchor":"end","font-size":"11"},v)}
 for(const v of [0,50,100,150,200,250].filter(v=>v<=xmax)){el("text",{x:x(v),y:184,fill:"#a0ada4","text-anchor":"middle","font-size":"11"},v)}
 for(const r of rows){el("polyline",{points:r.history.map(v=>x(v.step)+","+y(v.loss_nats_per_token)).join(" "),fill:"none",stroke:COLORS[r.method],"stroke-width":"2.4","stroke-linecap":"round","stroke-linejoin":"round"})}
 return svg;
}
async function drawLM(){
 const rows=await Promise.all(["pooled","balanced","parity"].map(m=>json("research/"+m+"-lm.json")));
 const panel=$("lm-content");panel.replaceChildren();
 $("lm-status").textContent="3 TRAINED / CPU PILOT";
 const facts=cell("div","","lm-facts");
 for(const f of [fmt(rows[0].params)+" parameters each",rows[0].layers+" transformer layers",rows[0].steps+" steps × "+rows[0].batch+" sentences", rows[0].context+" token context","Same raw indices · seed "+rows[0].seed])facts.append(cell("span",f));panel.append(facts);
 const div=cell("div","","table-scroll"),table=document.createElement("table");
 const cap=cell("caption","Held-out bits per UTF-8 byte (lower is better)","sr-only");table.append(cap);
 const thead=document.createElement("thead"),head=document.createElement("tr");["Tokenizer","English","Luganda","Runyankole","Acholi","Byte-weighted overall"].forEach(v=>head.append(cell("th",v)));thead.append(head);table.append(thead);
 const tb=document.createElement("tbody");
 const agg=r=>LANGS.reduce((n,l)=>n+r.test[l].nll_nats,0)/(Math.log(2)*LANGS.reduce((n,l)=>n+r.test[l].bytes,0));
 const best=rows.reduce((a,b)=>agg(a)<agg(b)?a:b),base=agg(rows[0]),par=agg(rows[2]);
 for(const r of rows){const row=document.createElement("tr");if(r.method===best.method)row.className="highlight";row.append(cell("td",LABELS[r.method]));LANGS.forEach(l=>row.append(cell("td",r.test[l].bpb.toFixed(3))));row.append(cell("td",agg(r).toFixed(3),"ratio-near"));tb.append(row)}
 table.append(tb);div.append(table);panel.append(div);
 const summary=cell("p","Observed test result: "+LABELS[best.method]+" has the lowest overall BPB ("+agg(best).toFixed(3)+"). ParityBPE scored "+par.toFixed(3)+" versus pooled "+base.toFixed(3)+". Token parity did not automatically translate into better language modeling. Single seed and only 250 steps; no downstream task accuracy claim.","lm-summary");panel.append(summary);
 const layout=cell("div","","lm-chart");const title=cell("div","Training loss traces · nats / token","micro");layout.append(title,svgLoss(rows));const legend=cell("div","","lm-legend");rows.forEach(r=>{const x=cell("span",LABELS[r.method]);x.style.color=COLORS[r.method];legend.append(x)});layout.append(legend,cell("p","Per-token trajectories diagnose optimization within each tokenizer only; they are not directly comparable language-quality metrics across vocabularies. Held-out BPB above is text-normalized.","note"));panel.append(layout);
}
Promise.all([json("research/benchmark.json"),json("research/budget4096/benchmark.json")]).then(([a,b])=>{results={"1024":a,"4096":b};$("dataset-revision").textContent=a.revision.slice(0,12);drawBenchmark()}).catch(err=>{$("research-note").textContent="Could not load benchmark data.";console.error(err)});
for(const id of ["res-budget","res-split","res-metric"])$(id).addEventListener("change",drawBenchmark);
drawLM().catch(err=>{$("lm-status").textContent="Model results unavailable";console.error(err)});
