"use strict";

const OPERATOR_SCHEMA='achernar-public-sky-operator-v1';

function decodeDraft(data, header, entries, allowScenario=false){
 const invalid='Choose a matching development draft.';
 const check=(ok,msg=invalid)=>{if(!ok)throw Error(msg)};
 const operator=data?.schema===OPERATOR_SCHEMA;
 check(operator||allowScenario,'Open an editor export to resume. Proposal files belong in the bounds calculator.');
 check(data&&typeof data==='object'&&Object.keys(data).length===Object.keys(header).length,invalid);
 for(const [k,v] of Object.entries(header))if(k!=='items'){
  check(data[k]===(k==='schema'&&operator?OPERATOR_SCHEMA:v));
 }
 check(Array.isArray(data.items)&&data.items.length<=entries.size);
 const images=new Map(), fields=operator?['runs','proposals']:['runs'];
 const size=header.size**2;
 for(const row of data.items){
  check(row&&typeof row.id==='string'&&!images.has(row.id)&&Object.keys(row).length===2+fields.length);
  const entry=entries.get(row.id);
  check(entry&&entry.key===row.key&&fields.every(field=>Array.isArray(row[field])));
  const count=fields.reduce((n,field)=>n+row[field].length,0);
  check(count>0&&count<=entry.open);
  const allowed=new Uint8Array(size), values=new Uint8Array(size).fill(255);
  for(let i=0;i<entry.allowed.length;i+=2)allowed.fill(1,entry.allowed[i],entry.allowed[i]+entry.allowed[i+1]);
  for(const field of fields){
   let end=0;
   for(const run of row[field]){
    check(Array.isArray(run)&&run.length===3&&run.every(Number.isSafeInteger));
    const [start,n,label]=run;
    check(start>=end&&n>0&&start+n<=size&&label>=0&&label<=2);
    for(let j=start;j<start+n;j++){
     check(allowed[j]&&values[j]===255,'Draft touches a locked or already assigned pixel.');
     values[j]=label+(field==='proposals'?3:0);
    }
    end=start+n;
   }
  }
  images.set(row.id,values);
 }
 return {images,operator};
}
