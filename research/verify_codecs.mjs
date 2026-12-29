import fs from "node:fs";
import assert from "node:assert/strict";
import {makeCodec} from "../dist/research/codec.js";
const cases=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
for(const [path,examples] of Object.entries(cases)){
 const model=JSON.parse(fs.readFileSync("dist/research/"+path+".json","utf8"));const {api}=makeCodec(model);
 for(const {text,ids} of examples){
  assert.deepEqual(api.encode(text),ids,path);assert.equal(api.decode(ids),text);
 }
}
console.log("PASS: browser and Python BPE produce identical IDs on multilingual text and byte-edge cases.")
