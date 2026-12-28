"use strict";
const $=id=>document.getElementById(id), fmt=x=>x.toLocaleString('en-US'),
 pct=x=>(100*x).toFixed(1)+'%', num=x=>(x<0?'−':'+')+Math.abs(x).toFixed(2);
const {original,consensus,majority,initial,total,open,ties}=SUMMARY;
const entries=Object.entries(DETAILS);
const zeros=x=>x.free[0]<=0&&x.free[1]>=0;
const danger=(a,b)=>b[1].conflicts-a[1].conflicts||b[1].remaining-a[1].remaining;
const first=[...entries].sort(danger);
const label=r=>'Frame '+String(r.rank).padStart(2,'0');
const url=id=>'review.html?id='+encodeURIComponent(id);
const make=(tag,txt,cls)=>{
 const el=document.createElement(tag);
 if(txt!=null)el.textContent=txt;
 if(cls)el.className=cls;
 return el;
};
const thumb=(id,row)=>{
 const img=make('img');img.src='source/'+id+'.png';img.alt=label(row)+' public all-sky exposure';
 return img;
};
$('intro').textContent=entries.length+' priority images  ·  Two passes of three readers  ·  All proposals need review';
$('start').href=url(first[0][0]);
for(const [title,metric,color] of [['Published labels only',original,'#a8c5db'],['Confident agreement',consensus,'#86e3c7'],['Every proposal accepted',majority,'#f4c075']]){
 const [lo,hi]=metric.free;
 const range=make('div',null,'range'),top=make('div',null,'row'),track=make('div',null,'track'),bar=make('i');
 range.style.setProperty('--tone',color);
 top.append(make('span',title),make('span',num(lo)+' to '+num(hi),'num'));
 bar.style.left=((lo+10)/17*100)+'%';bar.style.width=((hi-lo)/17*100)+'%';
 track.append(bar);range.append(top,track);$('plot').append(range);
}
$('answer').textContent=zeros(majority)&&zeros(consensus)?'All three ranges still cross zero.':'Review all assumptions before comparing models.';
$('width').textContent='Filling all '+fmt(open)+' gaps would narrow the range by '+pct(majority.reduction)+'. Confident three-way agreement alone narrows it by '+pct(consensus.reduction)+'. Both estimates depend on the proposed labels being correct.';
for(const [id,r] of first.slice(0,2)){
 const a=make('a',null,'frame'),clip=make('span',label(r));a.href=url(id);
 clip.append(make('b','↗'));a.append(thumb(id,r),clip);$('pair').append(a);
}
const mistakes=first.slice(0,2).reduce((s,x)=>s+x[1].conflicts,0);
$('explanation').textContent='Confident votes conflicted with published labels '+fmt(mistakes)+' times across the two review passes. '+
 (first[0][1].related.includes(first[1][0])?'Compare these same-day exposures for fixed patterns. ':'Inspect each exposure and its predecessor. ')+
 'Copying is disabled on flagged frames.';
for(const [big,small] of [
 [pct(consensus.pixels/open),'of open pixels had confident agreement'],
 [pct(majority.accuracy),'of published pixels matched the full vote'],
 [pct(majority.recall),'of known obstructions were identified'],
 [fmt(entries.reduce((n,e)=>n+e[1].usable,0)),'pixels eligible for manual copying']]){
 const el=make('div',null,'metric');el.append(make('h3',big),make('span',small));$('quality').append(el);
}
$('how').textContent='The comparison stays fixed at '+original.images+' images from '+original.episodes+' episodes. The teams examined only the first '+entries.length+' of '+total+' priorities. One group saw a single exposure and a new group saw it with earlier context. Readers voted without seeing model outputs or published masks. The second group’s full vote includes low-certainty guesses, with the third reader breaking '+fmt(ties)+' three-way ties. The confident layer requires three certain votes and drops a three-pixel rim at class and confidence boundaries. Its agreement with the published sample was '+pct(consensus.accuracy)+' over '+pct(consensus.coverage)+' coverage. The overlap check covers selected regions only.';
function render(){
 const rule=$('sort').value;
 const compare=({rank:(a,b)=>a[1].rank-b[1].rank,review:danger,
  remaining:(a,b)=>b[1].remaining-a[1].remaining,
  disagree:(a,b)=>b[1].disagree/b[1].open-a[1].disagree/a[1].open})[rule];
 $('cards').replaceChildren();
 for(const [id,r] of [...entries].sort(compare)){
  const a=make('a',null,'card'),title=make('div',null,'row'),box=make('div',null,'caption');
  a.href=url(id);
  const flagged=!!r.conflicts;
  title.append(make('b',label(r)),make('span',flagged?'Overlap conflict':r.usable?'Check proposals':'Manual review',flagged?'flag':'flag clear'));
  box.append(title,make('small',pct(r.disagree/r.open)+' disagree'),make('small',r.remaining.toFixed(3)+' pp remaining'));
  a.append(thumb(id,r),box);$('cards').append(a);
 }
}
$('sort').onchange=render;render();
