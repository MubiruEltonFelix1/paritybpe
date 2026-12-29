const $ = id => document.getElementById(id);
const examples = {
  health:["Can you help me find the hospital?","Osobola okunnyamba okuzuula eddwaliro?"],
  thanks:["Thank you very much.","Webale nnyo."],
  books:["I want to read books.","Njagala okusoma ebitabo."],
  school:["I am going to school today.","Leero ŋŋenda ku ssomero."],
  help:["Can you help me?","Osobola okunnyamba?"]
};
import { loadResearchCodec } from "./research/codec.js";
const loaders = {
  pooled:()=>loadResearchCodec("pooled"),
  balanced:()=>loadResearchCodec("balanced"),
  parity:()=>loadResearchCodec("parity"),
  pooled4096:()=>loadResearchCodec("budget4096/pooled"),
  balanced4096:()=>loadResearchCodec("budget4096/balanced"),
  parity4096:()=>loadResearchCodec("budget4096/parity"),
  cl100k_base: async () => {
    const [api, {default:ranks}] = await Promise.all([
      import("./lib/encoding/cl100k_base.js"),import("./lib/bpeRanks/cl100k_base.js")
    ]); return {api,ranks};
  },
  o200k_base: async () => {
    const [api, {default:ranks}] = await Promise.all([
      import("./lib/encoding/o200k_base.js"),import("./lib/bpeRanks/o200k_base.js")
    ]); return {api,ranks};
  }
};
const formatter = new Intl.NumberFormat("en-US");
const number = n => formatter.format(n);
const money = n => new Intl.NumberFormat("en-US",{style:"currency",currency:"USD",maximumFractionDigits:2}).format(n);
const signed = n => (n>0?"+":n<0?"−":"") + number(Math.abs(n));
const signedMoney = n => (n>0?"+":n<0?"−":"") + money(Math.abs(n));
const keyCache = new Map();
let stats = null, generation = 0, timer, toastTimer;
const input = {en:$("text-en"),lg:$("text-lg")};
const utf8 = new TextEncoder();
const rawDecoder = new TextDecoder("utf-8",{fatal:true});
const words = text => text.trim() ? text.trim().split(/\s+/u).length : 0;
const visible = s => s.replace(/ /g,"␣").replace(/\n/g,"↵").replace(/\r/g,"␍").replace(/\t/g,"⇥");
function getTokenLabel(rank,id){
  if(typeof rank==="string") return {value:visible(rank),raw:false, detail:JSON.stringify(rank)};
  if(Array.isArray(rank)||ArrayBuffer.isView(rank)){
    const bytes=Uint8Array.from(rank); const hex=Array.from(bytes,x=>x.toString(16).padStart(2,"0")).join(" ");
    try{const decoded=rawDecoder.decode(bytes);return {value:visible(decoded),raw:false,detail:JSON.stringify(decoded)+" · bytes "+hex}}
    catch{return {value:hex.toUpperCase(),raw:true,detail:"Raw UTF-8 bytes "+hex.toUpperCase()+" (part of a character)"}}
  }
  return {value:"#"+id,raw:true,detail:"Token ID "+id};
}
function toast(msg){
  const el=$("toast");el.textContent=msg;el.hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.hidden=true,2500);
}
function chipActive(name){
  document.querySelectorAll("[data-preset]").forEach(b=>{
    const active=b.dataset.preset===name;b.classList.toggle("active",active);b.setAttribute("aria-pressed",String(active));
  })
}
function displayTokens(lang, ids, ranks) {
  const area=$("tokens-"+lang); const frag=document.createDocumentFragment();
  if(!ids.length){const span=document.createElement("span");span.className="token-empty";span.textContent="Enter text to see its tokens.";frag.append(span);}
  ids.forEach((id,i)=>{
    const {value,raw,detail}=getTokenLabel(ranks[id],id);
    const chip=document.createElement("span");chip.className="token t"+i%4+(raw?" raw":"");chip.tabIndex=0;
    chip.title="Token "+id+" · "+detail;
    chip.setAttribute("aria-label",chip.title);
    const val=document.createElement("span");val.textContent=value || "∅";
    const meta=document.createElement("small");meta.textContent=id;
    chip.append(val,meta);frag.append(chip);
  });
  area.replaceChildren(frag);
}
function getStats(text,api){
  const ids=api.encode(text,{disallowedSpecial:new Set()});
  const w=words(text);
  return {text,ids,count:ids.length,words:w,chars:[...text].length,bytes:utf8.encode(text).length,tokensPerWord:w?ids.length/w:0};
}
function width(id,n,max){$(id).style.width=(max?100*n/max:0)+"%"}
function drawCosts(){
  const requests=Number($("requests").value);
  const rate=Math.max(0,Math.min(10000,Number($("rate").value)||0));
  $("requests-val").textContent=number(requests);
  if(!stats) return;
  const en=stats.en.count*requests*rate/1e6,lg=stats.lg.count*requests*rate/1e6;
  $("cost-en").textContent=money(en);$("cost-lg").textContent=money(lg);$("cost-delta").textContent=signedMoney(lg-en);
}
function render(result,ranks){
  const {en,lg}=result;stats=result;
  for(const lang of ["en","lg"]){
    const s=result[lang];
    $("count-"+lang).textContent=number(s.count);
    $("metrics-"+lang).textContent=number(s.words)+" words · "+number(s.chars)+" chars · "+s.tokensPerWord.toFixed(2)+" tok/word";
    $("hero-"+lang).textContent=number(s.count)+" tokens";
    $("compare-"+lang+"-label").textContent=number(s.count);
    displayTokens(lang,s.ids,ranks);
  }
  const max=Math.max(en.count,lg.count);
  for(const lang of ["en","lg"]) for(const prefix of ["hero-","compare-"]){
    width(prefix+lang+(prefix==="hero-"?"-bar":""),result[lang].count,max);
  }
  const ratio=en.count?lg.count/en.count:null, delta=lg.count-en.count;
  const ratioText=(ratio===null?"—":ratio.toFixed(2)+"×");
  $("hero-ratio").textContent=ratioText;$("ratio").textContent=ratioText;
  $("delta").textContent=signed(delta);
  const pct=ratio===null?null:Math.round(Math.abs((ratio-1)*100));
  const caption=ratio===null?"Enter an English reference":delta===0?"Equal token count":pct+"% "+(delta>0?"more":"fewer")+" tokens";
  $("hero-caption").textContent=caption;
  $("ratio-desc").textContent=ratio===null?"A ratio requires a non-empty English reference.":delta===0?"The two inputs use the same number of tokens.":("This Luganda input uses "+pct+"% "+(delta>0?"more":"fewer")+" tokens than the English input.");
  drawCosts();
  document.querySelectorAll("[data-copy]").forEach(b=>b.disabled=false);$("download").disabled=false;
}
async function calculate(){
  const id=++generation, encoding=$("encoding").value;
  if(!keyCache.has(encoding))keyCache.set(encoding,loaders[encoding]());
  $("encoding-info").textContent="Loading vocabulary…";
  try{
    const {api,ranks}=await keyCache.get(encoding);
    if(id!==generation)return;
    $("encoding-info").textContent=number(api.vocabularySize)+" total vocabulary entries";
    render({encoding,en:getStats(input.en.value,api),lg:getStats(input.lg.value,api)},ranks);
  }catch(e){
    if(id!==generation)return;
    keyCache.delete(encoding);
    $("encoding-info").textContent="Tokenizer could not load. Try switching encodings.";
    $("ratio-desc").textContent="Tokenization unavailable.";stats=null;
    document.querySelectorAll("[data-copy]").forEach(b=>b.disabled=true);$("download").disabled=true;
    console.error(e);
  }
}
function schedule(){clearTimeout(timer);timer=setTimeout(calculate,80)}
for(const lang of ["en","lg"]) input[lang].addEventListener("input",()=>{chipActive(null);schedule()});
$("encoding").addEventListener("change",calculate);
document.querySelectorAll("[data-preset]").forEach(b=>b.addEventListener("click",()=>{
  const [en,lg]=examples[b.dataset.preset];input.en.value=en;input.lg.value=lg;chipActive(b.dataset.preset);calculate();
}));
$("requests").addEventListener("input",drawCosts);$("rate").addEventListener("input",drawCosts);
document.querySelectorAll("[data-copy]").forEach(b=>b.addEventListener("click",async()=>{
  if(!stats)return;
  try{await navigator.clipboard.writeText(stats[b.dataset.copy].ids.join(", "));toast("Token IDs copied");}
  catch{toast("Copy unavailable in this browser. Use CSV export.");}
}));
function csvCell(v){let s=String(v);if(/^[=+@\-]/.test(s))s="'"+s;return '"'+s.replace(/"/g,'""')+'"'}
$("download").addEventListener("click",()=>{
  if(!stats)return;
  const fields=["encoding","language","text","token_count","word_count","unicode_code_points","utf8_bytes","token_ids","repeated_requests","price_usd_per_million","projected_cost_usd"];
  const requests=Number($("requests").value),rate=Math.max(0,Math.min(10000,Number($("rate").value)||0));
  const rows=[fields,...["en","lg"].map(l=>{const s=stats[l];return [stats.encoding,l,s.text,s.count,s.words,s.chars,s.bytes,s.ids.join(" "),requests,rate,s.count*requests*rate/1e6]})];
  const url=URL.createObjectURL(new Blob([rows.map(row=>row.map(csvCell).join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a");a.href=url;a.download="token-tax-experiment.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);toast("Experiment exported");
});
$("download").disabled=true;document.querySelectorAll("[data-copy]").forEach(b=>b.disabled=true);
calculate();
