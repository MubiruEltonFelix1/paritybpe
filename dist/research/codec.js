// Browser implementation of the exact research BPE (UTF-8 bytes; Unicode whitespace split).
const chunks = /[\p{White_Space}\u001c-\u001f]+|[^\p{White_Space}\u001c-\u001f]+/gu;
const textEncoder=new TextEncoder(),textDecoder=new TextDecoder();
export function makeCodec(model){
 const ranks=Array.from({length:256},(_,i)=>[i]);
 const pairRanks=new Map();
 model.merges.forEach(([a,b],i)=>{pairRanks.set(a+","+b,i);ranks.push([...ranks[a],...ranks[b]])});
 function encode(text){
  const ids=[];
  for(const part of text.match(chunks)||[]){
   let word=Array.from(textEncoder.encode(part));
   while(word.length>1){
    let best=Infinity,aa,bb;
    for(let i=0;i<word.length-1;i++){const rank=pairRanks.get(word[i]+","+word[i+1]);if(rank!==undefined&&rank<best){best=rank;aa=word[i];bb=word[i+1]}}
    if(best===Infinity)break;
    const next=[];
    for(let i=0;i<word.length;i++){
     if(word[i]===aa&&word[i+1]===bb){next.push(256+best);i++}else next.push(word[i])
    }word=next;
   }ids.push(...word);
  }return ids;
 }
 function decode(ids){return textDecoder.decode(Uint8Array.from(ids.flatMap(i=>ranks[i])))}
 return {api:{encode,decode,vocabularySize:ranks.length},ranks};
}
export async function loadResearchCodec(mode){
 const response=await fetch(new URL(mode+".json",import.meta.url));if(!response.ok)throw Error("Unable to load trained vocabulary");
 return makeCodec(await response.json());
}
