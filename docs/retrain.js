(function(){
const LABELS={promote:"promote",keep_champion:"keep champion",no_champion:"no champion yet"};
const asPct=x=>x==null?"n/a":(Math.round(x*1000)/10).toFixed(1)+"%";
const asMape=x=>x==null?"n/a":Number(x).toFixed(2)+"%";
const asRel=x=>x==null?"n/a":((x>0?"+":x<0?"−":"")+Math.abs(x*100).toFixed(1)+"%");
const esc=t=>String(t).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function side(title,s){
  if(!s) return `<div><b>${title}</b><p class="hint">none registered</p></div>`;
  return `<div><b>${title}</b> <code>${esc(s.version)}</code><table>`+
    `<tr><td>MAPE</td><td class="num">${asMape(s.mape)}</td></tr>`+
    `<tr><td>Interval coverage</td><td class="num">${asPct(s.coverage)}</td></tr>`+
    `<tr><td>Beats seasonal naive</td><td class="num">${s.beats_baseline?"yes":"no"}</td></tr></table></div>`;
}
function block(title,b,hint){
  if(!b) return "";
  const cls=b.decision==="promote"?"pass":b.decision==="keep_champion"?"warn":"pass";
  return `<div class="retrain-block"><h4>${title}</h4><p class="hint">${hint}</p>`+
    `<p>Decision: <span class="decision ${b.decision}">${LABELS[b.decision]||b.decision}</span>`+
    (b.relative_improvement==null?"":` · relative MAPE improvement ${asRel(b.relative_improvement)}`)+`</p>`+
    `<div class="grid">${side("Champion",b.champion)}${side("Challenger",b.challenger)}</div>`+
    `<ul class="dq">${(b.reasons||[]).map(r=>`<li class="${cls}">${esc(r)}</li>`).join("")}</ul></div>`;
}
function renderRetrain(){
  const host=document.getElementById("retrain"); if(!host||!window.RETRAIN) return;
  const sel=document.getElementById("series");
  const name=sel&&sel.value, s=name&&window.RETRAIN.series[name], t=window.RETRAIN.thresholds||{};
  if(!s){host.innerHTML='<p class="hint">No champion/challenger results in this export. Run python scripts/export_retrain.py.</p>';return;}
  host.innerHTML=`<p class="hint" style="margin:0 0 10px">Same rolling-origin backtest for both models. Promote only if challenger MAPE improves by at least ${asPct(t.min_relative_improvement)} relative, still beats seasonal naive, coverage stays at or above ${asPct(t.min_coverage)}, and coverage does not drop more than ${asPct(t.max_coverage_drop)} vs the champion.</p>`+
    block("Current production champion",s.current,"Retrain with today's config against the champion in champions.json.")+
    block("If the champion were last generation's GBM",s.weaker_champion,"Same gate, weaker champion: this is the promote path.");
}
fetch("retrain.json").then(r=>r.json()).then(d=>{
  window.RETRAIN=d;
  const sel=document.getElementById("series");
  if(sel){sel.addEventListener("change",renderRetrain);}
  renderRetrain();
  const wait=setInterval(()=>{if(sel&&sel.value){renderRetrain();clearInterval(wait);}},50);
  setTimeout(()=>clearInterval(wait),5000);
}).catch(()=>{
  const host=document.getElementById("retrain");
  if(host) host.innerHTML='<p class="hint">Could not load retrain.json.</p>';
});
})();
