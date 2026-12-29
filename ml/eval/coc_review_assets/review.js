"use strict";
const $=id=>document.getElementById(id), entries=PACKET.items.filter(e=>DETAILS[e.id])
 .sort((a,b)=>DETAILS[a.id].rank-DETAILS[b.id].rank), N=PACKET.size, length=N*N;
const colors=[[83,203,243,187],[243,247,254,183],[245,141,144,202]], empty=[239,180,79,76];
const canvas=$('overlay'),ctx=canvas.getContext('2d'),ring=$('ring').getContext('2d');
const byId=new Map(entries.map((e,i)=>[e.id,i])), drafts=new Map();
const draftEntries=new Map(entries.map(e=>[e.id,e]));
const header={schema:PACKET.schema,revision:PACKET.revision,size:N,dev_only:true,training_approved:false,draft:true,items:[]};
const currency=n=>n.toLocaleString('en-US'), note=(s,error=false)=>{$('msg').textContent=s;$('msg').classList.toggle('error',error)};
const fresh=()=>new Uint8Array(length).fill(255);
let ix=0, pen=-1, allowed, values, dirty=false, before, previous, pointer=null, active=false, changed=false;
let historyBack=[], historyForward=[], peek=false, queue=0;
function area(entry) {
  const a=new Uint8Array(length);
  let total=0,end=0;
  for(let i=0;i<entry.allowed.length;i+=2) {
    const start=entry.allowed[i],count=entry.allowed[i+1];
    if(start<end||count<=0||start+count>length) throw Error("Invalid active region");
    a.fill(1,start,start+count);end=start+count;total+=count;
  }
  if(total!==entry.open)throw Error("Region count changed");
  return a;
}
function assign(id,labels){
  if(labels.some(z=>z!==255))drafts.set(id,labels);
  else drafts.delete(id);
}
function progress(){
  const item=entries[ix];
  let marked=0, proposed=0;
  for(const k of values){if(k<3)marked++; else if(k!==255)proposed++}
  $('coverage').textContent=(100*marked/item.open).toFixed(1)+'%';
  $('prog').value=marked/item.open;
  $('todo').textContent=currency(item.open-marked)+' of '+currency(item.open)+' pixels awaiting your marks.'+
    (proposed?' '+currency(proposed)+' unreviewed proposals.':'')+(item.held?' '+item.held+' source conflicts locked.':'');
  $('memory').textContent=(dirty?'Unexported · ':'')+drafts.size+' draft'+(drafts.size===1?'':'s');
  $('export').disabled=!drafts.size&&!dirty;
  $('undo').disabled=earlier||!historyBack.length;
  $('redo').disabled=earlier||!historyForward.length;
  $('position').textContent='Image '+(ix+1)+' of '+entries.length;
}
function draw(){
  queue=0;
  const picture=ctx.createImageData(N,N);
  const p=picture.data,layer=$('layer').value;
  for(let i=0;i<length;i++){
    if(allowed[i]){
      const a=tint(i,layer);
      p[4*i]=a[0];p[4*i+1]=a[1];p[4*i+2]=a[2];p[4*i+3]=a[3];
    }else p[4*i+3]=100;
  }
  ctx.putImageData(picture,0,0);
}
function redraw(){if(!queue)queue=requestAnimationFrame(draw)}
function visibility(){
 $('plate').classList.toggle('past',earlier&&!peek);
 const visible=$('show').checked&&!peek;
 canvas.style.opacity=visible?'1':'0';
 $('ring').style.opacity=visible?'1':'0';
}
function zoom(){
 let size=N*Number($('zoom').value);
 if(!size)size=Math.floor(Math.min($('viewer').clientWidth,$('viewer').clientHeight));
 $('plate').style.width=size+'px';$('plate').style.height=size+'px';
}
function choosePen(value){
 if(pointer!==null)finish();
 if(value!==-1){
  if(earlier)return;
  if($('layer').value!=='work')editView();
 }
 pen=value;
 for(const button of document.querySelectorAll('[data-pen]'))button.setAttribute('aria-pressed',String(Number(button.dataset.pen)===pen));
 $('plate').classList.toggle('inspect',pen===-1);
 if(pen!==-1)$('show').checked=true;
 visibility();
 ring.clearRect(0,0,N,N);
}
function selectImage(n){
 if(n<0||n>=entries.length)return;
 if(pointer!==null)finish();
 active=false;peek=false;earlier=false;
 ix=n;
 const item=entries[n], group=Math.floor(n/10);
 $('batch').value=String(group);$('pick').replaceChildren();
 for(let i=group*10;i<Math.min(group*10+10,entries.length);i++)$('pick').add(new Option('Frame '+(i+1),String(i)));
 $('pick').value=String(n);
 $('prev').disabled=n===0;$('next').disabled=n===entries.length-1;
 $('identity').textContent=item.id+'  ·  LenghuSky-8';
 $('plate').classList.add('busy');
 allowed=area(item);
 values=drafts.get(item.id)||fresh();
 historyBack=[];historyForward=[];
 choosePen(-1);$('show').checked=true;visibility();
 $('viewer').scrollLeft=$('viewer').scrollTop=0;
 $('sky').onload=()=>{
  const img=$('sky');
  if(img.naturalWidth!==N||img.naturalHeight!==N){note('Unexpected camera dimensions. Drawing disabled.',true);return}
  $('plate').classList.remove('busy');active=true;
 };
 $('sky').onerror=()=>note('The camera file is missing. Keep the source folder beside this page.',true);
 $('sky').src='source/'+item.id+'.png';
 $('xy').textContent='512 × 512';
 stageDetails();progress();redraw();
}
function xy(e){
 const r=canvas.getBoundingClientRect();
 return [Math.floor((e.clientX-r.left)*N/r.width),Math.floor((e.clientY-r.top)*N/r.height)];
}
function stroke(x,y){
 const radius=(Number($('brush').value)-1)/2;
 for(let j=Math.max(0,y-radius);j<=Math.min(N-1,y+radius);j++){
  const w=Math.floor(Math.sqrt(radius*radius-(j-y)**2));
  for(let i=Math.max(0,x-w);i<=Math.min(N-1,x+w);i++){
   const p=j*N+i;
   if(allowed[p]&&values[p]!==pen){values[p]=pen;changed=true}
  }
 }
}
function move(e){
 const [x,y]=xy(e);
 ring.clearRect(0,0,N,N);
 if(x>=0&&y>=0&&x<N&&y<N)$('xy').textContent=x+', '+y+' · '+(allowed[y*N+x]?'Open':'Locked');
 if(pen!==-1){
  ring.beginPath();ring.arc(x+.5,y+.5,Number($('brush').value)/2,0,Math.PI*2);
  ring.lineWidth=2;ring.strokeStyle='#172436';ring.stroke();ring.lineWidth=.8;ring.strokeStyle='#fff';ring.stroke();
 }
 if(e.pointerId!==pointer)return;
 const [a,b]=previous, steps=Math.max(1,Math.abs(x-a),Math.abs(y-b));
 for(let j=1;j<=steps;j++)stroke(Math.round(a+(x-a)*j/steps),Math.round(b+(y-b)*j/steps));
 previous=[x,y];
 if(changed)redraw();
}
function finish(){
 if(pointer===null)return;
 pointer=null;
 if(changed){
  historyBack.push(before);
  if(historyBack.length>24)historyBack.shift();
  historyForward=[];assign(entries[ix].id,values);
  dirty=true;progress();redraw();
  note('Your draft stays in this tab. Export a JSON copy before closing or reloading.');
 }
 changed=false;before=null;
}
canvas.onpointerdown=e=>{
 if(earlier||$('layer').value!=='work'||pointer!==null||e.button!==0||!active||peek||!$('show').checked||pen===-1)return;
 e.preventDefault();canvas.setPointerCapture(e.pointerId);
 pointer=e.pointerId;previous=xy(e);before=values.slice();changed=false;move(e);
};
canvas.onpointermove=move;
canvas.onpointerup=e=>{if(pointer===e.pointerId){move(e);finish()}};
canvas.onpointercancel=canvas.onlostpointercapture=e=>{if(pointer===e.pointerId)finish()};
canvas.onpointerleave=()=>{ring.clearRect(0,0,N,N);$('xy').textContent='512 × 512'};
function restore(from,to){
 finish();if(earlier||!from.length)return;
 editView();
 to.push(values);values=from.pop();assign(entries[ix].id,values);dirty=true;redraw();progress();
 note('Your draft has changed. Export a fresh copy to keep it.');
}
function encode(labels,proposed=false){
 const runs=[];
 for(let i=0;i<length;){
  const c=labels[i];let j=i+1;
  while(j<length&&labels[j]===c)j++;
  if(c!==255&&((c>=3)===proposed))runs.push([i,j-i,c%3]);
  i=j;
 }
 return runs;
}
function exportDraft(){
 finish();
 const items=Array.from(drafts,([id,labels])=>({id,key:entries[byId.get(id)].key,
  runs:encode(labels),proposals:encode(labels,true)}));
 const offered={...header,schema:OPERATOR_SCHEMA,items};
 const url=URL.createObjectURL(new Blob([JSON.stringify(offered)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download='achernar-public-'+new Date().toISOString().replace(/[:.]/g,'-')+'.json';
 document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
 dirty=false;progress();note('Download requested. Keep the JSON file to resume your work. No source labels changed.');
}
async function importDraft(file){
 if(!file)return;
 try{
  if(file.size>128*1024**2)throw Error("Draft file is too large.");
  const data=JSON.parse(await file.text());
  const {images}=decodeDraft(data,header,draftEntries);
  if(PACKET.blind&&data.items.some(row=>row.proposals.length))throw Error('Independent review accepts manual marks only.');
  finish();
  const imports=new Map();
  for(const [id,labels] of images){
   const combined=drafts.has(id)?drafts.get(id).slice():fresh();
   for(let j=0;j<length;j++){
    const k=labels[j];
    if(k===255)continue;
    if(combined[j]!==255&&combined[j]!==k)throw Error('The file conflicts with a current draft. Export before reopening in a fresh tab.');
    combined[j]=k;
   }
   imports.set(id,combined);
  }
  const old=drafts.size;
  for(const [id,v]of imports)drafts.set(id,v);
  dirty=dirty||old>0;
  $('layer').value='work';
  selectImage(imports.size?byId.get(imports.keys().next().value):ix);
  note('Restored '+imports.size+' image drafts as recorded in the file. Export a merged copy after editing.');
 }catch(err){note('Nothing imported. '+(err instanceof SyntaxError?'Choose a JSON draft.':err.message),true)}
}
for(let i=0;i<Math.ceil(entries.length/10);i++)$('batch').add(new Option('Batch '+String(i+1).padStart(2,'0'),String(i)));
$('batch').onchange=()=>selectImage(10*Number($('batch').value));
$('pick').onchange=()=>selectImage(Number($('pick').value));
$('prev').onclick=()=>selectImage(ix-1);$('next').onclick=()=>selectImage(ix+1);
$('open').onclick=()=>$('load').click();
$('load').onchange=()=>{const f=$('load').files[0];$('load').value='';importDraft(f)};
$('export').onclick=exportDraft;
$('undo').onclick=()=>restore(historyBack,historyForward);$('redo').onclick=()=>restore(historyForward,historyBack);
$('show').onchange=()=>{finish();visibility()};
$('zoom').onchange=zoom; window.addEventListener('resize',zoom);
for(const button of document.querySelectorAll('[data-pen]'))button.onclick=()=>choosePen(Number(button.dataset.pen));
$('brush').oninput=()=>$('diameter').textContent=$('brush').value+' px';
window.addEventListener('keydown',event=>{
 const key=event.key.toLowerCase();
 if(event.ctrlKey||event.metaKey){
  if(key==='z'){event.preventDefault();$(event.shiftKey?'redo':'undo').click()}return;
 }
 if(event.altKey||event.target.matches('select,input,textarea'))return;
 if(key===' '&&!event.target.matches('button,summary')){finish();peek=true;event.preventDefault();visibility();return}
 if(event.repeat)return;
 if(key==='arrowright')selectImage(ix+1);
 if(key==='arrowleft')selectImage(ix-1);
 if(['1','2','3','v','e'].includes(key))choosePen(({1:0,2:1,3:2,v:-1,e:255})[key]);
});
window.addEventListener('keyup',e=>{if(e.key===' '){peek=false;visibility()}});
window.addEventListener('blur',()=>{peek=false;visibility();finish()});
window.addEventListener('beforeunload',e=>{if(dirty||changed){e.preventDefault();e.returnValue=true}});
let earlier=false, layers={}, offset=-1;
const info=()=>DETAILS[entries[ix].id];
function expand(list){
 const a=fresh();
 for(const [i,n,c] of list||[])a.fill(c,i,i+n);
 return a
}
function stageDetails(){
 const detail=info();
 offset=-1;
 layers={screened:expand(detail.screened),consensus:expand(detail.consensus),majority:expand(detail.majority),unanimous:expand(detail.unanimous),initial:expand(detail.initial)};
 $('earlier').src='prior/'+entries[ix].id+'.jpg';
 $('elapsed').textContent=Math.floor(detail.age/60)+'m '+String(detail.age%60).padStart(2,'0')+'s apart';
 if(!PACKET.blind)showProposals(detail);
 $('peers').replaceChildren();
 if(detail.sequence){
  for(const [i,seconds] of detail.sequence.entries()){
   const step=i-6, button=document.createElement('button');
   button.textContent=step===0?'Target':(step>0?'+':'')+step;
   button.dataset.step=String(step);
   button.title=seconds+' seconds relative to target';
   button.onclick=()=>{
    finish();choosePen(-1);peek=false;earlier=step!==0;
    if(earlier){
     offset=step;
     $('earlier').src='prior/'+entries[ix].id+(step===-1?'':'_'+step)+'.jpg';
    }
    setView();
   };
   $('peers').append(button);
  }
 }
 for(const other of detail.related){
  const btn=document.createElement('button');btn.textContent='Same day · '+DETAILS[other].rank;
  btn.onclick=()=>selectImage(byId.get(other));$('peers').append(btn);
 }
 $('reasons').open=false;
 earlier=false;
 setView();
}
function showProposals(detail){
 $('dissent').textContent=(100*detail.disagree/detail.open).toFixed(1)+'% differ';
 $('accepted').textContent=currency(detail.sure)+' of '+currency(detail.open)+' editable pixels have three confident votes away from a boundary.';
 $('narratives').replaceChildren();
 detail.notes.forEach((s,j)=>{
  const p=document.createElement('p'),b=document.createElement('b');
  b.textContent='Reader '+('ABC'[j])+'  ';p.append(b,document.createTextNode(s));$('narratives').appendChild(p);
 });
 $('safety').textContent=detail.conflicts
  ?'Published checks found agreement errors on this image. Copying is disabled. Inspect the originals.'
  :detail.usable?currency(detail.usable)+' pixels agree across both passes and pass the overlap checks. Review before keeping them.'
  :'No matching proposals passed both checks. Paint only what you can identify.';
 $('safety').classList.toggle('warn',!!detail.conflicts);
}
function setView(){
 const key=$('layer').value;
 $('plate').classList.toggle('past',earlier&&!peek);
 $('time').textContent=earlier?'Current exposure':'Earlier exposure';
 if(info().sequence){
  const seconds=Math.abs(info().sequence[offset+6]);
  const label=Math.floor(seconds/60)+'m '+String(seconds%60).padStart(2,'0')+'s '+(offset<0?'earlier':'later');
  $('time').textContent=earlier?'Return to target':'Compare';
  $('elapsed').textContent=earlier?label:'Target · editable';
  $('earlier').alt='Context frame '+label;
  for(const btn of $('peers').querySelectorAll('[data-step]')){
   btn.setAttribute('aria-pressed',String(Number(btn.dataset.step)===(earlier?offset:0)));
  }
 }
 $('time').setAttribute('aria-pressed',String(earlier));
 $('copySafe').disabled=earlier||!info().usable;
 $('explain').textContent=earlier?'Context frame, read-only. Return to the current exposure to edit.':({
  work:PACKET.blind?'Mark the current exposure. Hold Space to inspect the original.':'Solid colors are operator marks. Patterned proposals still need your marks. Hold Space for the original.',
  screened:'Both teams agreed confidently and passed the available overlap checks. Amber gaps still need review.',
  consensus:'Only confident three-way agreement is colored. Amber pixels remain unresolved.',
  majority:'Sensitivity only. Includes uncertain guesses and a third-reader tiebreak. Editing opens your draft.',
  disagree:'Pink marks pixels with conflicting votes. Published labels stay hidden and locked.',
  change:'Gold marks where the proposed class differs from the single-frame pass.'
 })[key];
 for(const id of ['show','brush'])$(id).disabled=earlier;
 for(const el of document.querySelectorAll('[data-pen]'))el.disabled=earlier;
 progress();redraw();visibility();
}
function tint(i,layer){
 switch(layer){
  case 'disagree':return layers.unanimous[i]===255?[255,85,144,195]:[65,118,137,34];
  case 'change':return layers.majority[i]!==layers.initial[i]?[255,178,60,195]:[65,118,137,34];
  case 'work':{
   const value=values[i];
   if(value===255)return empty;
   if(value<3)return colors[value];
   return ((i%N+Math.floor(i/N))%6<3)?colors[value-3]:empty;
  }
  default:{const val=layers[layer][i];return val===255?empty:colors[val]}
 }
}
function toggleTime(){
 finish();choosePen(-1);earlier=!earlier;peek=false;setView();visibility()
}
$('time').onclick=toggleTime;
$('layer').onchange=()=>{finish();choosePen(-1);earlier=false;$('show').checked=true;setView();visibility()};
$('copySafe').onclick=()=>{
 finish();
 if(earlier||!active||!info().usable)return;
 const prior=values.slice();let n=0;
 for(let i=0;i<length;i++){
  if(allowed[i]&&values[i]===255&&layers.screened[i]!==255){values[i]=layers.screened[i]+3;n++}
 }
 if(n){historyBack.push(prior);if(historyBack.length>24)historyBack.shift();historyForward=[];assign(entries[ix].id,values);dirty=true}
 $('layer').value='work';$('show').checked=true;setView();visibility();
 note(n?currency(n)+' suggestions added. Paint over each region you can confirm. Undo reverses the copy.':'No eligible gaps left for these proposals.');
};
function editView(){
 earlier=false;$('layer').value='work';$('show').checked=true;setView();visibility();
}

const params=new URLSearchParams(location.search);
if(PACKET.blind){
 document.querySelector('h1').textContent='Independent sky review';
 $('reviewHome').removeAttribute('href');
 $('layer').options.length=1;
 $('layer').parentElement.style.display='none';
 $('copySafe').style.display='none';
 $('reasons').hidden=true;
 $('accepted').textContent=(entries[0]&&DETAILS[entries[0].id].sequence?'Use the numbered buttons below the image to compare six earlier and six later exposures. ':'Compare with the earlier exposure. ')+'Include stars and the Milky Way in clear sky. Mark thin cloud where visible.';
 $('safety').textContent='Use Blocked only where contamination hides the sky. Leave uncertain boundaries blank.';
 $('areaGuide').textContent='Amber shows the full active area. Scoring preserves all existing survey labels.';
 document.querySelector('footer').textContent='LenghuSky-8 · Public development images · Independent drafts only. No model training, approval or upload.';
}
$('brush').oninput();
selectImage(byId.get(params.get('id'))??0);zoom();
if([...$('layer').options].some(o=>o.value===params.get('layer'))){
 $('layer').value=params.get('layer');setView();
}
$('earlier').onerror=()=>{earlier=false;setView();note('Context exposure unavailable. Keep the prior folder beside this page.',true)};
