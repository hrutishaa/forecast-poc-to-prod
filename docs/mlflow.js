fetch("mlflow.json").then(r=>r.ok?r.json():null).then(d=>{
  const el=document.getElementById("mlflow");
  if(!d||!el){if(el)el.closest("section").hidden=true;return;}
  const pct=x=>x==null?"—":(x*100).toFixed(0)+"%";
  const n=(x,d=2)=>x==null?"—":Number(x).toFixed(d);
  const hdr='<tr><th>Series</th><th>Model</th><th>Version</th><th class="num">MAPE</th><th class="num">sMAPE</th><th class="num">RMSE</th><th class="num">Coverage</th><th>Champion</th></tr>';
  const rows=(d.runs||[]).map(r=>`<tr><td>${r.series}</td><td>${r.model_name}</td><td><code>${r.version}</code></td>`+
    `<td class="num">${n(r.backtest_mape)}%</td><td class="num">${n(r.backtest_smape)}%</td><td class="num">${n(r.backtest_rmse)}</td>`+
    `<td class="num">${pct(r.interval_coverage)}</td><td>${r.champion?"yes":""}</td></tr>`).join("");
  el.innerHTML=`<p class="hint" style="margin:0 0 8px">These rows come from real training runs logged to a local MLflow file store (params: model name, config hash, horizon; metrics: backtest MAPE / sMAPE / RMSE and 12-month holdout interval coverage). The file registry is still the default; MLflow is optional.</p>`+
    `<div class="tablewrap"><table>${hdr}${rows}</table></div>`+
    `<p class="hint" style="margin:8px 0 0">Swipe the table sideways on a small screen to see every column. Reproduce: <code>pip install '.[mlflow]'</code> then <code>FORECAST_REGISTRY=mlflow python -m forecast.train</code> and <code>mlflow ui --backend-store-uri ./mlruns</code>.</p>`;
}).catch(()=>{const s=document.getElementById("mlflow"); if(s) s.closest("section").hidden=true;});
