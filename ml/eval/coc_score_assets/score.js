"use strict";
const {header,ids,studies,presets}=STUDY;
const $=s=>document.getElementById(s);
const fmt=x=>x.toLocaleString('en-US'), signed=x=>(x<0?'−':'+')+Math.abs(x).toFixed(2);
const width=([lo,hi])=>hi-lo;
const description={
 original:['Original comparison','Always use the temporal correction when available. Keep the original RGB obstruction mask and camera rule.'],
 guarded:['Guarded reports','Use verified history or a single frame. Withhold suspected repeats, low-margin reports and high obstruction scores.'],
 warnings:['Preserve all warnings','Also keep vetoes from the original RGB risk score and the history-availability check. This variant was designed after reviewing failures.']
};
const requireValue=(value,message)=>{if(!value)throw Error(message)};

function validate(data){
 const invalid='Choose a development draft exported from this 50-frame review.';
 requireValue(data&&typeof data==='object'&&Object.keys(data).length===Object.keys(header).length,invalid);
 for(const [k,v] of Object.entries(header))if(k!=='items')requireValue(data[k]===v,invalid);
 requireValue(Array.isArray(data.items)&&data.items.length>0&&data.items.length<=Object.keys(ids).length,invalid);
 const counts=Object.create(null);
 for(const row of data.items){
  requireValue(row&&Object.hasOwn(ids,row.id)&&!Object.hasOwn(counts,row.id),invalid);
  const item=ids[row.id];
  requireValue(item.key===row.key&&Array.isArray(row.runs)&&row.runs.length>0&&row.runs.length<=item.open,invalid);
  const allowed=new Uint8Array(512*512),stats=[0,0,0];
  for(let i=0;i<item.allowed.length;i+=2)allowed.fill(1,item.allowed[i],item.allowed[i]+item.allowed[i+1]);
  let end=0;
  for(const run of row.runs){
   requireValue(Array.isArray(run)&&run.length===3&&run.every(Number.isSafeInteger),invalid);
   const [start,n,label]=run;
   requireValue(start>=end&&n>0&&start+n<=allowed.length&&label>=0&&label<=2,invalid);
   for(let i=start;i<start+n;i++)requireValue(allowed[i], 'The draft touches a locked pixel.');
   end=start+n;stats[label]+=n;
  }
  counts[row.id]=stats;
 }
 return counts;
}

// The loss is piecewise linear in one shared truth fraction. Check both
// endpoints and the closest attainable fractions bracketing each kink.
// Whole-number cross products here are all below 512^4 < 2^53.
function identify(piece,added){
 const [sky,cloud,blocked]=piece.counts.map((x,i)=>x+added[i]);
 const n=piece.support-blocked;
 requireValue(sky+cloud>0&&sky+cloud<=n,'Invalid camera area.');
 const low=cloud/n,high=(n-sky)/n,points=new Set([low,high]);
 function knot(a,b){
  if(a*n<=cloud*b||a*n>=(n-sky)*b)return;
  const mult=Math.floor(n/b);
  if(mult*a>=cloud&&mult*(b-a)>=sky){points.add(a/b);return}
  let below=low,above=high;
  for(let d=sky+cloud;d<=n;d++){
   const left=Math.min(d-sky,Math.floor(d*a/b));
   const right=Math.max(cloud,Math.ceil(d*a/b));
   if(left>=cloud)below=Math.max(below,left/d);
   if(right<=d-sky)above=Math.min(above,right/d);
  }
  points.add(below);points.add(above);
 }
 for(const [a,b,total] of piece.predictions){knot(a,total);knot(b,total)}
 let lo=Infinity,hi=-Infinity;
 for(const q of points){
  let loss=0;
  for(const [a,b,total,w] of piece.predictions){
   loss+=100*w*(Math.abs(q-b/total)-Math.abs(q-a/total));
  }
  lo=Math.min(lo,loss);hi=Math.max(hi,loss);
 }
 return [lo,hi];
}

function update(study,counts){
 let [lo,hi]=study.free;
 const gains=[];
 for(const [id,piece] of Object.entries(study.parts)){
  const next=counts[id]?identify(piece,counts[id]):piece.before;
  lo+=next[0]-piece.before[0];hi+=next[1]-piece.before[1];
  if(width(next)>1e-8)gains.push({rank:ids[id].rank,amount:width(next)});
 }
 requireValue(study.free[0]-1e-8<=lo&&lo<=hi+1e-8&&hi<=study.free[1]+1e-8,'Unexpected non-nested range.');
 return {range:[lo,hi],gains:gains.sort((a,b)=>b.amount-a.amount)};
}
function make(tag,text,cls){
 const el=document.createElement(tag);if(cls)el.className=cls;
 if(text!=null)el.textContent=text;return el;
}
function panel(key,study,counts){
 const {range,gains}=update(study,counts),[lo,hi]=range;
 const row=make('section'),body=make('div'),result=make('div',null,'answer');
 const label=description[key];
 body.append(make('div',study.images+' images  ·  '+study.episodes+' episodes','over'),
  make('h2',label[0]),make('p',label[1]));
 result.append(make('strong',signed(lo)+' to '+signed(hi)+' pp'),make('span',
  width(range).toFixed(2)+' pp wide  ·  '+(100*(1-width(range)/width(study.free))).toFixed(1)+'% removed'));
 const track=make('div',null,'track');
 function bar([a,b],cls){
  const item=make('i',null,cls);
  item.style.left=((a+10)/17*100)+'%';item.style.width=((b-a)/17*100)+'%';
  return item;
 }
 track.append(bar(study.free,'old'),bar(range,'new'));
 const extra=make('div',null,'bottom'),word=lo>0?'Single frame favored':hi<0?'Temporal favored':'Either model can win';
 extra.append(make('b',word));
 const remaining=gains.slice(0,3).map(x=>'#'+x.rank+' ('+x.amount.toFixed(3)+')').join('  ·  ');
 extra.append(make('small',remaining?'Most range left in this batch, pp   '+remaining:'No more range to remove in this batch.'));
 row.append(body,result,track,extra);return row;
}
function render(counts,label){
 const total=Object.values(counts).reduce((n,x)=>n+x[0]+x[1]+x[2],0);
 const parts=Object.entries(studies).map(([k,s])=>panel(k,s,counts));
 $('out').replaceChildren(...parts);
 $('message').textContent=label+'  ·  '+Object.keys(counts).length+' images  ·  '+fmt(total)+' proposed pixels';
 $('message').classList.remove('error');
}
function preview(){
 const name=$('preset').value;
 render(name==='base'?{}:presets[name],$('preset').selectedOptions[0].textContent);
}
$('preset').onchange=preview;
$('import').onclick=()=>$('file').click();
$('file').onchange=async()=>{
 const file=$('file').files[0];$('file').value='';
 if(!file)return;
 try{
  requireValue(file.size<=128*1024**2,'File is too large.');
  const counts=validate(JSON.parse(await file.text()));
  render(counts,file.name);$('preset').selectedIndex=-1;
 }catch(err){
  $('preset').value='base';preview();
  $('message').textContent='Published bounds restored. '+(err instanceof SyntaxError?'Choose a valid JSON file.':err.message);
  $('message').classList.add('error');
 }
};
preview();
