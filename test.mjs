import assert from 'node:assert/strict';
import * as cl from './dist/lib/encoding/cl100k_base.js';
import * as o from './dist/lib/encoding/o200k_base.js';
const pairs=[
 ["Can you help me find the hospital?","Osobola okunnyamba okuzuula eddwaliro?",8,14,8,13],
 ["Thank you very much.","Webale nnyo.",5,6,5,4],
 ["I want to read books.","Njagala okusoma ebitabo.",6,11,6,8],
];
for(const [en,lg,ce,clg,oe,olg] of pairs){
 for(const [encoder,e,l] of [[cl,ce,clg],[o,oe,olg]]){
  assert.equal(encoder.encode(en).length,e);assert.equal(encoder.encode(lg).length,l);
  assert.equal(encoder.decode(encoder.encode(en)),en);assert.equal(encoder.decode(encoder.encode(lg)),lg);
 }
}
for(const encoder of [cl,o])for(const s of ["","Leero ŋŋenda ku ssomero.","👋🏾\nLuganda","<|endoftext|>"]){
 const ids=encoder.encode(s,{disallowedSpecial:new Set()});assert.equal(encoder.decode(ids),s);
}
console.log("PASS: both encodings, known token counts, round-trips, Unicode, empty text, literal special markers");
