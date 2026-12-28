"use strict";
// All data are local. No network reads, storage mutations or user imports.
if (typeof RESULTS === "undefined") {
  const banner = document.getElementById("error");
  banner.hidden = false;
  banner.textContent = "Could not open the review data. Keep data.js and the frames folder beside index.html.";
  throw new Error(banner.textContent);
}
const {summary, pilot, samples} = RESULTS;
const el = id => document.getElementById(id);
const say = (id, message) => { el(id).textContent = message; };
const setHTML = (id, content) => { el(id).innerHTML = content; };
const nfmt = value => value.toLocaleString("en-US");
const pp = (n, digits = 2) => {
  const size = Math.abs(n);
  if (size < 1e-9) return (0).toFixed(digits);
  return (n < 0 ? "−" : "+") + size.toFixed(Math.max(digits, Math.ceil(-Math.log10(size)) + 1));
};
const bounds = pair => pp(pair[0]) + " to " + pp(pair[1]) + " pp";
const percentage = (x, digits = 1) => x == null ? "—" : (x * 100).toFixed(digits) + "%";
const total = a => a.reduce((sum, x) => sum+x, 0);
const rank = n => String(n).padStart(3, "0");
const methods = {
  supported:"Supported interiors", complete:"All suggestions", strict:"Strict interiors", unanimous:"Unanimous",
  majority:"Initial majority", fourth:"Adjudicator", a:"Reader A", b:"Reader B", c:"Reader C"
};
const groups = {all:"All captures",pilot:"First 50",additional:"Additional images",other_episodes:"Nights outside pilot"};
const classNames = ["Clear", "Cloud", "Obstructed"];
const pilotNights = new Set(samples.filter(x => x.rank <= 50).map(x => x.episode));
const full = summary.spatial.all;
const initial = pilot.spatial.all;
const ranges = summary.comparisons;
const results = ranges.original.results;
function choose(id, entries, selected) {
  el(id).replaceChildren(...Object.entries(entries).map(([key, label]) => new Option(label, key)));
  if (Object.hasOwn(entries, selected)) el(id).value = selected;
}
function table(headers, rows) {
  const head = headers.map(s => `<th scope="col">${s}</th>`).join("");
  const body = rows.map(row => `<tr>${row.map(cell => typeof cell === "object"
    ? `<td class="${cell.ink}">${cell.value}</td>` : `<td>${cell}</td>`).join("")}</tr>`).join("");
  return `<div class="table" tabindex="0"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}
function metric(label, value, note) {
  return `<div class="metric">${label}<b>${value}</b><small>${note}</small></div>`;
}
function decision([lower, upper]) {
  return upper < 0 ? "The range favors using history." : lower > 0 ? "The range favors a single frame." :
    "Either method could have lower error.";
}
function bar(label, range, extent, ink) {
  const x = v => (v-extent[0]) / (extent[1]-extent[0])*100;
  return `<div class="range"><div class="spread"><span>${label}</span>
    <span class="datum" style="color:${ink}">${bounds(range)}</span></div>
    <div class="track" aria-hidden="true" style="--zero:${x(0)}%">
     <i style="left:${Math.max(0,x(range[0]))}%;width:${Math.max(0,x(range[1])-x(range[0]))}%;background:${ink}"></i>
    </div></div>`;
}
function updateBounds() {
  const arm = el("arm").value, key = el("method").value;
  const {original, results:estimates} = ranges[arm];
  const method = el("budget").value, count = Number(el("level").value);
  const error = estimates[key][method][count];
  const first = pilot.comparisons[arm].results;
  const frac = method === "max_percent_per_image";
  const amount = frac ? count+"% errors" : count+(count === 1 ? " failed episode" : " failed episodes");
  const rows = [
    ["Published labels only", original.free, "#a1b7d0"],
    ["First 50 · all suggestions", first.complete.free, "#98c5fc"],
    ["Supported interiors", estimates.supported.free, "#cbb3ff"],
    ["All suggestions · includes guesses", estimates.complete.free, "#81e3d3"],
    [methods[key]+" · "+amount, error, "#fac483"]
  ];
  const names = {original:"Existing RGB obstruction cutoff", guarded:"History verification and repeat vetoes",
    warnings:"Preserve obstruction warnings"};
  const interior = estimates.supported.free;
  say("headline", `The survey alone allows ${bounds(original.free)}. Accepting the supported interiors narrows the range to ${bounds(interior)}. ${decision(interior)}`);
  const scope=RESULTS.inScope[arm];
  say("population", `${names[arm]}. Fixed comparison of ${nfmt(original.cases)} calls on ${original.images} images across ${original.episodes} episodes. It includes ${scope.scored} reviewed images. Additional labels can narrow this range on ${scope.informative} of them.`);
  setHTML("intervals", rows.map(([name, pair, color]) => bar(name, pair, original.free, color)).join(""));
  const scenario = frac ? `Up to ${count}% of proposed pixels in each image may change class.` :
    `Any ${count} entire ${count===1?"episode":"episodes"} may revert to published labels alone.`;
  say("conclusion", scenario+" "+decision(error)+" The remaining width is "+(error[1]-error[0]).toFixed(2)+" pp.");
}
function budget() {
  const frac = el("budget").value === "max_percent_per_image";
  say("levelLabel", frac ? "Per image" : "Episodes");
  const levels = frac ? [0,1,5,10,20,25,50,100] : [1,2,5,10];
  choose("level", Object.fromEntries(levels.map(n => [n, n + (frac ? "%" : "")])), frac ? "10" : "1");
  updateBounds();
}
function findings() {
  say("size", `${samples.length} images · ${full.episodes} episodes`);
  const pilotBounds = pilot.comparisons.original.results.complete.free;
  const gain = pilot.decision.remaining_pp.toFixed(2);
  const next = samples.length>50 ? "We extended the review." : "The pilot met the criteria to continue.";
  say("pilotReason", `Counting every suggestion as correct gave ${bounds(pilotBounds)} after 50 images. Either model could win. Another 198 images offered ${gain} pp of potential narrowing. The initial majority matched ${percentage(initial.hidden.majority.accuracy)} of concealed controls. ${next} The table includes guesses.`);
  const steps = [["First 50",initial,pilot.comparisons.original.results.complete]];
  if (samples.length>50) steps.push(["Full queue",full,results.complete]);
  setHTML("stages", table(["Stage","Pixels proposed","Width","Removed"], steps.map(([name,s,r]) =>
    [name, nfmt(s.eligible), r.width.toFixed(2)+" pp", percentage(r.reduction)])));
  say("supportedText", `The three initial readers disagreed on ${percentage(full.contested/full.eligible)} of open pixels. The fourth review changed the majority on ${nfmt(full.changed)} pixels. Only ${percentage(full.proposals.supported/full.eligible)} passed the supported-interior rule.`);
  setHTML("overviewPerformance",table(["Proposals","Control coverage","Agreement"],
    ["complete","supported","strict"].map(k => [methods[k],percentage(full.hidden[k].coverage),percentage(full.hidden[k].accuracy)])));
  for (const id of ["arm","method","level"]) el(id).onchange = updateBounds;
  el("budget").onchange = budget;
  budget();
}
const frameCache = new Map(), pending = new Map();
window.acceptFrame = frame => {
  const key = frame.n;
  if (!pending.has(key)) return;
  const {resolve} = pending.get(key);
  pending.delete(key);
  frameCache.set(key, frame);
  if (frameCache.size > 12) frameCache.delete(frameCache.keys().next().value);
  resolve(frame);
};
function readFrame(n) {
  if (frameCache.has(n)) return Promise.resolve(frameCache.get(n));
  if (pending.has(n)) return pending.get(n).task;
  let resolve, reject;
  const task = new Promise((ok, fail) => { resolve=ok; reject=fail; });
  pending.set(n, {task, resolve});
  const script = document.createElement("script");
  script.src = "frames/"+n+".js";
  script.onload = script.onerror = () => {
    if (pending.has(n)) {
      pending.delete(n);
      reject(new Error("Could not open frame "+n+". Keep the frames folder beside index.html."));
    }
    script.remove();
  };
  document.head.appendChild(script);
  return task;
}
const palette = [[55,228,177], [255,166,49], [247,73,158], [245,228,67], [160,150,255]];
function overlay(id, frame, key, opacity) {
  const ctx = el(id).getContext("2d");
  const image = ctx.createImageData(512,512);
  if (key !== "raw") {
    const category = key === "conflict" ? 3 : key === "changes" ? 4 : null;
    const data = frame.labels[key] || frame.filtered[key] || frame[key];
    for (const [offset, count, k] of data) {
      const [r,g,b] = palette[category ?? k];
      for (let i = 4*offset; i < 4*(offset+count); i+=4) {
        image.data[i] = r; image.data[i+1] = g; image.data[i+2] = b; image.data[i+3] = Math.round(opacity*2.55);
      }
    }
  }
  ctx.putImageData(image,0,0);
}
function showError(e) {
  el("error").hidden = false;
  say("error", e.message);
}
const featured = [5,6,1,27,40,49];
let feature = 0;
async function preview(move=0) {
  feature = (feature+move+featured.length)%featured.length;
  const position = feature, row = samples[featured[position]-1];
  const mask = await readFrame(row.number);
  if (position !== feature) return;
  say("sampleLabel","#"+rank(row.rank));
  el("previewRaw").src = "frames/"+row.number+".png";
  el("featureOpen").href = el("sampleLink").href = "#atlas/"+row.rank;
  overlay("previewMask",mask,"complete",64);
  say("featureText", `${nfmt(row.eligible)} proposed pixels. The initial readers disagreed on ${percentage(row.contested/row.eligible)}. Color marks only areas missing from the survey.`);
}

function errors(m) {
  const seen = total(m.map(row => row[0]+row[1]+row[2]));
  const correct = total(m.map((row,i) => row[i]));
  const n = total(m.map(total));
  return {seen, correct, wrong:seen-correct, n, accuracy:seen ? correct/seen : null};
}
function inGroup(row, key) {
  switch (key) {
    case "all": return true;
    case "pilot": return row.rank <= 50;
    case "additional": return row.rank > 50;
    case "other_episodes": return !pilotNights.has(row.episode);
    case "contested": return row.contested > 0;
    case "changed": return row.changed > 0;
    case "fallback": return row.route !== "paired";
    case "low": return (errors(row.hidden.complete).accuracy ?? 1) < .5;
    default: return false;
  }
}
const order = {
  rank:r => r.rank,
  conflict:r => -r.contested/r.eligible,
  control:r => -errors(r.hidden.complete).wrong,
  residual:r => -r.impact.supported.remaining,
  coverage:r => total(r.proposals.supported)/r.eligible
};
let visible = [], current = null, frame = null, point = null, sequence = 0, referenceVersion = 0;
const modes = {...methods, matched_supported:"Supported · agreement filter", matched_complete:"All · agreement filter",
  conflict:"Reader disagreement", changes:"Revised majority", raw:"Untinted current"};
function label(id) {return el(id).selectedOptions[0].textContent;}
function refreshOverlay() {
  if (!frame || frame.n !== current?.number) return;
  const selected = el("overlay").value, reference = el("reference").value;
  const referenceRaw = reference === "prior" || reference === "current";
  const opacity = Number(el("opacity").value);
  const old = reference === "prior";
  el("turn").hidden=!old || current.rim.best!=="rot180";
  const turned=!el("turn").hidden && el("turn").getAttribute("aria-pressed")==="true";
  say("turn", turned ? "Reset orientation" : "Turn prior 180°");
  el("referenceImage").style.transform = turned ? "rotate(180deg)" : "";
  const file = "frames/"+current.number+(old ? ".jpg" : ".png");
  if (el("referenceImage").getAttribute("src") !== file) {
    referenceVersion++;
    el("referenceImage").src = file;
  }
  overlay("referenceLayer",frame,referenceRaw ? "raw" : reference,opacity);
  overlay("overlayLayer",frame,selected,opacity);
  const delay = Math.floor(current.seconds/60)+" m "+current.seconds%60+" s";
  say("referenceCaption",label("reference")+(old ? " · "+delay+" before current"+(turned?" · 180° display only":"") : ""));
  say("overlayCaption",label("overlay")+(selected==="raw" ? "" : " · open pixels only"));
  say("flip",old ? "Compare current" : "Compare earlier");
  const mask = current.proposals[selected] || current.filtered[selected]?.counts;
  const amount = mask ? total(mask) : selected === "changes" ? current.changed :
    selected === "conflict" ? current.contested : 0;
  const cells = [["Survey labels",total(current.original)],["Protected conflicts",current.locked],
    ["Open for review",current.eligible],[modes[selected],amount]];
  if (mask) cells.push(...mask.map((n,k) => ["↳ "+classNames[k],n]));
  setHTML("frameBreakdown",table(["Layer","Pixels","Of active camera"],
    cells.map(([k,n]) => [k,nfmt(n),percentage(n/current.support)])));
  const confusion = current.hidden[selected] || current.filtered[selected]?.hidden;
  const error = confusion ? errors(confusion) : null;
  say("controlCaption", !error ? "Select a reading to reveal its agreement with the concealed control." :
    error.seen ? `On the concealed control, ${nfmt(error.correct)} of ${nfmt(error.seen)} classified pixels matched (${percentage(error.accuracy)}). ${nfmt(error.n-error.seen)} received no class.` :
      error.n ? "No control pixels were assigned under this rule." : "This quadrant contains no published control pixels.");
  probe();
}
function valueAt(runs, index) {
  let first=0, last=runs.length;
  while (first<last) {
    const m=(first+last)>>1, [i,n,k]=runs[m];
    if (index<i) last=m;
    else if (index>=i+n) first=m+1;
    else return k;
  }
  return null;
}
function probe() {
  if (!point || !frame) {
    say("probe","Select the overlay to inspect a location. Published and protected pixels are locked.");
    return;
  }
  const [x,y] = point, at = runs => valueAt(runs,512*y+x);
  const place = `x ${x} · y ${y}   |   `;
  const truth = at(frame.known);
  if (at(frame.active) === null) say("probe",place+"Outside the camera");
  else if (truth !== null) {
    const kind = at(frame.concealed) !== null ? "concealed control" :
      at(frame.context) !== null ? "visible to readers" : "buffer";
    say("probe",place+"Published "+classNames[truth].toLowerCase()+" · "+kind);
  } else if (at(frame.labels.complete) === null) say("probe",place+"Protected conflict");
  else {
    const keys=["a","b","c","fourth","complete","supported"], selected=el("overlay").value;
    if (!keys.includes(selected) && (frame.labels[selected] || frame.filtered[selected])) keys.push(selected);
    say("probe",place+keys.map(k =>
      (k.length===1 ? k.toUpperCase() : modes[k])+" "+(classNames[at(frame.labels[k] || frame.filtered[k])] || "open")).join("  ·  "));
  }
}
async function inspect(row) {
  const ticket = ++sequence;
  current=row; frame=null; point=null;
  el("turn").setAttribute("aria-pressed","false");
  const pos = visible.indexOf(row);
  el("inspection").hidden = !row;
  el("noMatches").hidden = !!row;
  el("back").disabled = pos <= 0;
  el("forward").disabled = pos < 0 || pos+1 === visible.length;
  el("capture").disabled = !row;
  say("place",row ? `${pos+1} of ${visible.length}` : "0 of 0");
  if (!row) {
    el("inspection").removeAttribute("aria-busy");
    say("captureTitle","Sky atlas"); say("idCode",""); return;
  }
  say("captureTitle",`Capture ${rank(row.rank)}   ·   ${row.episode.split(":")[1]}`);
  say("idCode",row.id+"  ·  Reader ID "+row.number);
  showContext(row);
  say("area",nfmt(row.support)+" active pixels");
  el("capture").value = String(row.rank);
  el("inspection").setAttribute("aria-busy","true");
  el("inspection").style.visibility = "hidden";
  const data = await readFrame(row.number);
  if (ticket !== sequence) return;
  frame=data;
  el("currentImage").src = "frames/"+row.number+".png";
  say("adjudicator",data.notes.fourth);
  el("readerNotes").replaceChildren(...["a","b","c"].map(key => {
    const details = document.createElement("details"), heading=document.createElement("summary");
    const note=document.createElement("p");
    heading.textContent=methods[key]; note.textContent=data.notes[key]; details.append(heading,note);
    return details;
  }));
  say("frameNote",`Reader disagreement covered ${percentage(row.contested/row.eligible)} of open pixels. The fourth pass changed ${nfmt(row.changed)} majority assignments. The supported interiors leave ${nfmt(row.eligible-total(row.proposals.supported))} open pixels unassigned.`);
  refreshOverlay();
  // A quick browse or reference swap cancels the previous image decode.
  // Only the currently selected pair can confirm readiness or report a failure.
  while (ticket === sequence) {
    const version = referenceVersion;
    try {
      await Promise.all([el("referenceImage").decode(), el("currentImage").decode()]);
    } catch (error) {
      if (ticket !== sequence) return;
      if (version !== referenceVersion) continue;
      throw error;
    }
    if (version === referenceVersion) break;
  }
  if (ticket !== sequence) return;
  el("inspection").removeAttribute("aria-busy");
  el("inspection").style.visibility = "";
}
function navigate(row) {
  if (row && location.hash !== "#atlas/"+row.rank) location.hash = "atlas/"+row.rank;
  else inspect(row).catch(showError);
}
function filterAtlas(target, reset=false) {
  if (reset && !inGroup(target,el("cohort").value)) el("cohort").value = "all";
  const orderBy = order[el("sort").value];
  visible = samples.filter(r => inGroup(r,el("cohort").value))
    .sort((a,b) => orderBy(a)-orderBy(b) || a.rank-b.rank);
  el("capture").replaceChildren(...visible.map(r =>
    new Option("#"+rank(r.rank)+" · "+r.episode.split(":")[1],r.rank)));
  const selected = visible.includes(target) ? target : visible[0];
  if (reset) inspect(selected).catch(showError);
  else navigate(selected);
}
function step(d) {
  const next = visible[visible.indexOf(current)+d];
  if (next) navigate(next);
}
function atlas() {
  choose("overlay",modes,"supported");
  for (const id of ["cohort","sort"]) el(id).onchange = () => filterAtlas(current);
  el("capture").onchange = () => navigate(samples[Number(el("capture").value)-1]);
  el("back").onclick = () => step(-1);
  el("forward").onclick = () => step(1);
  el("turn").onclick=()=>{
    el("turn").setAttribute("aria-pressed",el("turn").getAttribute("aria-pressed")==="true"?"false":"true");
    refreshOverlay();
  };
  el("flip").onclick = () => {el("reference").value=el("reference").value==="prior"?"current":"prior";refreshOverlay();};
  for (const id of ["reference","overlay"]) el(id).onchange = refreshOverlay;
  el("opacity").oninput = refreshOverlay;
  el("overlayLayer").onclick = e => {
    const box = e.currentTarget.getBoundingClientRect();
    point = [[e.clientX-box.left,box.width],[e.clientY-box.top,box.height]].map(([v,t]) =>
      Math.max(0,Math.min(511,Math.floor(v/t*512))));
    probe();
  };
  document.addEventListener("keydown", e => {
    if (el("atlas").hidden || !current || e.altKey || e.metaKey || e.ctrlKey ||
      e.target.closest("input,select,summary,textarea")) return;
    if (e.key==="ArrowLeft" || e.key==="ArrowRight") {e.preventDefault();step(e.key==="ArrowLeft"?-1:1);}
  });
}

function showContext(row) {
  const messages={
    paired:"The prior passed the history checks.",
    unverified_core:"Alignment of the central sky could not be verified.",
    unverified_alignment:"The alignment check was inconclusive.",
    core_misaligned:"The center of the image shifted.",
    near_duplicate:"The prior resembled a duplicate.",
    response_copy:"The two exposures were unusually similar after correcting the brightness."
  };
  let reason = messages[row.route] || "The prior could not be verified.";
  if(row.route!=="paired") reason += " The guarded estimate used the current image alone.";
  if(row.rim.best==="rot180") reason += " The horizon landmarks appear reversed. Rim correlation changes from "+
    row.rim.recorded.toFixed(2)+" to "+row.rim.score.toFixed(2)+" after a half turn.";
  say("comparedWith",reason);
  const linked = samples.filter(other=>other.episode===row.episode && other.rank!==row.rank);
  el("peers").replaceChildren();
  if (linked.length) {
    el("peers").append("Other reader IDs that night");
    for (const peer of linked) {
      const a=document.createElement("a"); a.href="#atlas/"+peer.rank;
      a.textContent=peer.number; a.title="Priority "+peer.rank;
      el("peers").append(a);
    }
  }
}
function compareRules(group) {
  const q=RESULTS.transfer.groups[group];
  const labels={old_single:"Earlier single image", old_pair:"Earlier time pair",
    plurality:"Most common class",nearest:"Nearest displayed label",majority:"Initial majority",
    complete:"All suggestions",supported:"Supported interiors",strict:"Strict interiors",
    matched_complete:"All · agreement filter",matched_supported:"Supported · agreement filter"};
  const titles=Object.keys(labels).filter(k=>q.tests[k]);
  function number(r){return r==null ? "—" : r.toFixed(2)}
  const base=q.tests.complete.fractions;
  const cols = ["Method","Coverage","Agreement","Images over 10% wrong¹","Cloud MAE (pp)","Obstruction MAE (pp)"];
  const rows=[["Visible labels alone","—","—","—",number(base.cloud?.before_pp),number(base.obstruction?.before_pp)]];
  for(const k of titles) {
    const t=q.tests[k], c=t.scores;
    rows.push([labels[k],percentage(c.coverage),percentage(c.accuracy),t.images_over_10pct_errors+" / "+c.scored_images,
      number(t.fractions.cloud?.after_pp),number(t.fractions.obstruction?.after_pp)]);
  }
  say("matchedHeadline",`${groups[group]} · ${q.images} exposures have both visible and concealed survey labels. The cloud-fraction comparison requires visible sky in the reference and includes ${base.cloud?.images||0}.`);
  setHTML("baselines",table(cols,rows));
  const conf=q.conflicts.complete, agree=q.tests.matched_supported;
  const {complete,supported}=RESULTS.transfer.corroboration;
  say("filterBound",`Across all ${samples.length} images the filter retained ${nfmt(complete.pixels)} suggestions. If correct, they give ${bounds(complete.comparisons.original.free)} for the original camera comparison. Filtering the supported interiors retained ${nfmt(supported.pixels)} and gives ${bounds(supported.comparisons.original.free)}. Both are exploratory checks.`);
  if(conf) {
    const denom=conf.control_conflicts;
    const nearest=denom ? percentage(conf.nearest_correct/denom) : "—";
    const agents=denom ? percentage(conf.reviewer_correct/denom) : "—";
    say("matchedNote",`¹ Errors among assigned control pixels. Where all suggestions and the nearest label differed, readers matched ${agents} of controls and the nearest label matched ${nearest}. Requiring the supported interiors to agree with the nearest label retained ${percentage(agree.scores.coverage)} of controls.`);
  }
}
function recoveryCheck() {
  const group=el("checkGroup").value, budget=el("recoveryBudget").value;
  const t=RESULTS.recovery.groups[group];
  say("recoveryLead", `${groups[group]} · Hiding ${nfmt(t.pixels)} known pixels on ${t.images} images widens the range from ${bounds(t.survey)} to ${bounds(t.masked)}. We restored only controls where each method proposed a class. All genuinely missing pixels stayed open.`);
  const labels={...methods,nearest:"Nearest displayed label",matched_supported:"Supported · agreement filter"};
  const keys=["complete","majority","supported","strict","nearest","matched_supported"];
  const rows=keys.map(k=>{
    const test=t.methods[k], trial=test.trials[budget];
    return [labels[k],percentage(t.pixels ? test.assigned/t.pixels : null),bounds(test.reference),bounds(trial.range),
      trial.excess_pp.toFixed(3)];
  });
  setHTML("recoveryTable",table(["Method","Coverage","Survey on subset","Suggestions on subset","Total inward shift (pp)"],rows));
  setHTML("endpointDetails",table(["Method","Images scored","Over budget","Cloud fraction endpoint lost¹","Error endpoint lost¹","Disjoint error ranges"],
    keys.map(k=>{
      const test=t.methods[k], trial=test.trials[budget];
      return [labels[k],test.images,trial.errors_over_budget,trial.excludes_sky_endpoint,trial.excludes_endpoint,trial.disjoint];
    })));
}
function validate() {
  const key = el("checkMethod").value, group = el("checkGroup").value;
  const s=summary.spatial[group], h=s.hidden[key];
  compareRules(group);
  recoveryCheck();
  setHTML("metrics",[
    metric("Control pixels",nfmt(h.available),h.images+" images in this group"),
    metric("Assigned",percentage(h.coverage),nfmt(h.scored)+" pixels"),
    metric("Agreement",percentage(h.accuracy),"Among assigned controls"),
    metric("Mean across episodes",percentage(h.mean_episode_accuracy),h.scored_episodes+" of "+h.episodes+" episodes")
  ].join(""));
  const rows = h.confusion.map((row,k) =>
    [classNames[k], ...row.map((n,j) => ({value:nfmt(n),ink:j===k?"match":j!==3 && n?"miss":""})),
      percentage(h.class_recall[k]),percentage(h.class_precision[k])]);
  setHTML("matrix", table(["Survey ↓ &nbsp; / &nbsp; Review →",...classNames,"Open","Recall","Precision"],rows));
  say("checksNote",`${methods[key]} assigned control pixels on ${h.scored_images} of ${h.images} images. On ${h.below_half} of those images, fewer than half the assigned control pixels matched.`);
  setHTML("allMethods",table(["Reading","Coverage","Agreement","Episode mean"],
    Object.keys(methods).map(k => [methods[k],percentage(s.hidden[k].coverage),
      percentage(s.hidden[k].accuracy),percentage(s.hidden[k].mean_episode_accuracy)])));
  const worst = samples.filter(r => inGroup(r,group)).map(r => [r,errors(r.hidden[key])])
    .filter(([,e]) => e.wrong>0).sort((a,b) => b[1].wrong-a[1].wrong).slice(0,6);
  setHTML("misses",worst.length ? table(["Capture","Date","Errors","Agreement"],
    worst.map(([r,e]) => [`<a data-mode="${key}" href="#atlas/${r.rank}">#${rank(r.rank)} ↗</a>`,
      r.episode.split(":")[1],nfmt(e.wrong),percentage(e.accuracy)])) : "<p>No assigned control errors in this selection.</p>");
}
function risk() {
  const names={guarded:"History checks",warnings:"Preserve warnings",median:"All three · median"};
  const selected=summary.risk[el("riskMethod").value], base=summary.risk.publisher;
  say("riskIntro",`Under this assumption, ${selected.gates.high} images exceeded 30% obstruction. The original RGB mask missed ${selected.missed_by_all} on every seed. Another ${selected.gates.ambiguous} images still straddle that cutoff. One image lacks geometry.`);
  setHTML("risks",table(["Rule","Unit","Issued","Good","Bad","Unresolved","Bad with published labels only"],
    Object.entries(names).map(([k,name]) => {
      const row=selected.outcomes[k];
      return [name,k==="median"?"Images":"Calls",row.issued,row.good,row.bad,row.unknown,base.outcomes[k].bad];
    })));
}
function checks() {
  choose("checkGroup",Object.fromEntries(Object.keys(summary.spatial).map(k=>[k,groups[k]])),"all");
  choose("checkMethod",methods,"supported");
  choose("riskMethod",{publisher:"Published labels only",...methods},"supported");
  el("checkGroup").onchange=el("checkMethod").onchange=validate;
  el("riskMethod").onchange=risk;
  el("recoveryBudget").onchange=recoveryCheck;
  el("misses").onclick=e=>{
    const a=e.target.closest("a");
    if (!a) return;
    el("reference").value="concealed";
    el("overlay").value=a.dataset.mode;
    el("cohort").value="all";
  };
  validate(); risk();
}
function files() {
  const names={"proposals.npz":"Three proposal masks per image · NumPy","exposures.csv":"Per-image counts · CSV","supported.json":"Supported suggestions · JSON",
    "complete.json":"All suggestions, including guesses · JSON","strict.json":"Strict suggestions · JSON",
    "matched_supported.json":"Supported · agreement filter · exploratory JSON",
    "matched_complete.json":"All · agreement filter · exploratory JSON",
    "sealed.json":"Review drawings, notes and hashes · JSON","summary.json":"Summary and sensitivity results · JSON",
    "records.json":"Controls by image · JSON","pilot.json":"First 50 · JSON",
    "transfer.json":"Comparison with spatial rules · JSON","recovery.json":"Recovery of known bounds · JSON",
    "context.csv":"History and orientation checks · CSV"};
  setHTML("fileLinks",Object.entries(names).map(([path,name]) =>
    `<a download href="download/${path}">${name} ↓</a>`).join(""));
  const usable=samples.filter(r=>r.route==="paired").length;
  say("exposureCaveat",`The original reader brief called the earlier images registered. They are chronological matches and can differ in orientation. Only ${usable} of ${samples.length} passed the separate history requirements for paired inference. The Sky atlas lists the outcome for each capture. Reader IDs in the notes differ from the public priority numbers.`);
  const rotated = samples.filter(r=>r.rim.best==="rot180");
  const tested=samples.filter(r=>r.rim.best==="identity").length;
  say("orientationCases",`Of ${samples.length} pairs, ${tested} had the highest rim correlation in the recorded orientation among eight rotations and reflections. This can flag gross orientation problems but cannot certify registration.`);
  for(const r of rotated) {
    const a=document.createElement("a"); a.href="#atlas/"+r.rank;
    a.textContent=`Compare capture ${rank(r.rank)}, where a half turn scored higher ↗`;
    a.onclick=()=>{ el("reference").value="prior";el("overlay").value="raw";el("cohort").value="all"; };
    el("orientationCases").append(" ",a);
  }
  say("receipt","Summary SHA-256   "+RESULTS.sha256);
}
const pages=["results","atlas","checks","files"];
function route() {
  const [requested, value] = location.hash.slice(1).split("/");
  const page=pages.includes(requested) ? requested : "results";
  const stay=!el(page).hidden && page==="atlas";
  for (const key of pages) el(key).hidden=key!==page;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.hash==="#"+page) a.setAttribute("aria-current","page"); else a.removeAttribute("aria-current");
  }
  if (page==="atlas") filterAtlas(samples[Number(value)-1] || current || samples[0],true);
  if (!stay) window.scrollTo(0,0);
}
function start() {
  findings(); atlas(); checks(); files();
  el("featureBack").onclick=()=>preview(-1).catch(showError);
  el("featureNext").onclick=()=>preview(1).catch(showError);
  for(const id of ["featureOpen","sampleLink"]) el(id).onclick=()=>{
    el("reference").value="prior"; el("overlay").value="complete"; el("cohort").value="all";
  };
  window.addEventListener("hashchange",route);
  route();
  preview().catch(showError);
}
try { start(); } catch (err) { showError(err); }
