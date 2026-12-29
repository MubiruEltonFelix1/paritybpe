import fs from "node:fs";
import path from "node:path";
import * as cl from "../dist/lib/encoding/cl100k_base.js";
import * as o from "../dist/lib/encoding/o200k_base.js";
const dir=process.argv[2]; if(!dir)throw Error("Usage: node research/score_reference.mjs DATA_DIR");
const langs=["eng","lug","nyn","ach"];
for(const [name,api] of [["cl100k_base",cl],["o200k_base",o]]){
 const result={method:name,vocab:api.vocabularySize,splits:{}};
 for(const split of ["dev","test"]){
  const vals=Object.fromEntries(langs.map(l=>[l,{lengths:[],words:0,bytes:0,chars:0}]));
  const samples=fs.readFileSync(path.join(dir,split+".jsonl"),"utf8").trim().split("\n").map(s=>JSON.parse(s).text).filter(t=>langs.every(l=>typeof t[l]==="string"&&t[l].trim()));
  for(const sample of samples) for(const l of langs){
    const s=sample[l],ids=api.encode(s,{disallowedSpecial:new Set()}); if(api.decode(ids)!==s)throw Error("Round-trip failure");
    const v=vals[l];v.lengths.push(ids.length);v.words+=s.trim().split(/\s+/u).length;v.bytes+=Buffer.byteLength(s);v.chars+=[...s].length;
  }
  result.splits[split]=vals;
 }
 fs.writeFileSync(path.join(dir,name+"-lengths.json"),JSON.stringify(result));
 console.log(name, Object.fromEntries(langs.map(l=>[l,result.splits.test[l].lengths.reduce((a,b)=>a+b,0)])));
}
