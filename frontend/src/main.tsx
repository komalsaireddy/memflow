import React from 'react';
import { createRoot } from 'react-dom/client';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import './style.css';

type AnyRecord = Record<string, any>;
const bytes = (n: unknown) => {
  if (typeof n !== 'number') return '—';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let x = n, i = 0;
  while (x >= 1024 && i < units.length - 1) { x /= 1024; i++; }
  return `${x.toFixed(1)} ${units[i]}`;
};

function App() {
  const [hardware, setHardware] = React.useState<AnyRecord | null>(null);
  const [metrics, setMetrics] = React.useState<AnyRecord | null>(null);
  const [experiments, setExperiments] = React.useState<AnyRecord[]>([]);
  const [modelId, setModelId] = React.useState('Qwen/Qwen3-0.6B');
  const [contextLengths, setContextLengths] = React.useState('512,1024,2048');
  const [contextText, setContextText] = React.useState('');
  const [questionsText, setQuestionsText] = React.useState('');
  const [researchMethod, setResearchMethod] = React.useState<'adaptive'|'kvzip'|'restorekv'>('adaptive');
  const [retention, setRetention] = React.useState('0.25');
  const [memoryBudgetGiB, setMemoryBudgetGiB] = React.useState('');
  const [researchMaxNewTokens, setResearchMaxNewTokens] = React.useState(128);
  const [researchResult, setResearchResult] = React.useState<AnyRecord|null>(null);
  const [repeats, setRepeats] = React.useState(2);
  const [busy, setBusy] = React.useState(false);
  const [notice, setNotice] = React.useState('');
  const [loadedModel, setLoadedModel] = React.useState('');
  const [apiConnected, setApiConnected] = React.useState(false);
  const [backendStatus, setBackendStatus] = React.useState<AnyRecord>({});
  const chartData = experiments.flatMap(exp => (exp.context_results ?? []).map((row: AnyRecord) => ({
    context: row.mean_actual_prompt_tokens, throughput: row.mean_output_tokens_per_second,
    accuracy: row.exact_retrieval_accuracy * 100, model: exp.model_id,
  })));

  const refresh = React.useCallback(async () => {
    const [h, m, e, models, health] = await Promise.all([
      fetch('/api/v1/hardware').then(r => r.json()),
      fetch('/api/v1/metrics').then(r => r.json()),
      fetch('/api/v1/experiments').then(r => r.json()),
      fetch('/api/v1/models').then(r => r.json()),
      fetch('/health').then(r => r.json()),
    ]);
    setHardware(h); setMetrics(m); setExperiments(e.experiments ?? []);
    setLoadedModel(models.loaded?.[0] ?? '');
    setBackendStatus(health.compression_methods ?? {});
    setApiConnected(true);
  }, []);
  React.useEffect(() => { refresh().catch(() => {setApiConnected(false);setNotice('Start the MemFlow API to connect this dashboard.');}); }, [refresh]);

  async function loadModel(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setNotice('Loading model weights…');
    try {
      const response = await fetch('/api/v1/models/load', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({model_id:modelId}) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail?.message ?? 'Model load failed');
      setLoadedModel(data.loaded); setNotice(`Loaded ${data.loaded}`);
    } catch (e) { setNotice(e instanceof Error ? e.message : 'Model load failed'); }
    finally { setBusy(false); }
  }

  async function runBenchmark(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setNotice('Running real full-cache retrieval trials…');
    try {
      const lengths = contextLengths.split(',').map(x => Number(x.trim())).filter(Number.isFinite);
      const response = await fetch('/api/v1/benchmarks', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({context_lengths:lengths,repeats,max_new_tokens:48}) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail?.message ?? 'Benchmark failed');
      setNotice(`Saved benchmark ${data.benchmark_id}`); await refresh();
    } catch (e) { setNotice(e instanceof Error ? e.message : 'Benchmark failed'); }
    finally { setBusy(false); }
  }

  async function runResearch(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setNotice('Constructing the query-agnostic cache and answering the question batch…');
    let contextId = '';
    try {
      const created = await fetch('/api/v1/contexts', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:contextText,owner:'local-user'})});
      const context = await created.json();
      if (!created.ok) throw new Error(context.detail?.message ?? 'Could not create context');
      contextId = context.context_id;
      const budget = Number(memoryBudgetGiB);
      const response = await fetch('/api/v1/cache/optimise', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({context_id:context.context_id,owner:'local-user',questions:questionsText.split('\n').map(q=>q.trim()).filter(Boolean),method:researchMethod,retention_ratio:Number(retention),memory_budget_bytes:Number.isFinite(budget) && budget>0 ? Math.floor(budget*1024**3) : null,max_new_tokens:researchMaxNewTokens})});
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail?.message ?? 'Research inference failed');
      setResearchResult(data); setNotice(data.adaptive_decision
        ? `AMC selected ${data.method} at ${Number(data.retention_ratio)*100}% retention; answered ${data.queries_answered} questions.`
        : `Completed ${data.queries_answered} queries after one context prefill.`);
    } catch (e) { setNotice(e instanceof Error ? e.message : 'Research inference failed'); }
    finally {
      if (contextId) await fetch(`/api/v1/contexts/${contextId}?owner=local-user`, {method:'DELETE'}).catch(()=>{});
      setBusy(false);
    }
  }

  return <main>
    <header><div><span className="eyebrow">INFERENCE SYSTEMS · LOCAL DEVELOPMENT</span><h1>MemFlow <em>AI</em></h1></div><span className="status"><i className={apiConnected?'online':'offline'}/> {apiConnected?'API connected':'API offline'}</span></header>
    <section className="grid">
      <article><label>Accelerator</label><strong>{hardware?.accelerator ?? '—'}</strong><small>{hardware?.gpu_name ?? hardware?.machine ?? 'detecting host'}</small></article>
      <article><label>System memory available</label><strong>{bytes(hardware?.system_memory_available_bytes)}</strong><small>host reading · best effort</small></article>
      <article><label>Active contexts</label><strong>{metrics?.active_contexts ?? '—'}</strong><small>local process only</small></article>
      <article><label>Loaded model</label><strong className="small-value">{loadedModel || 'None'}</strong><small>weights load on explicit request</small></article>
    </section>
    <section className="panel"><div><span className="eyebrow">INFERENCE LAB</span><h2>Run a real baseline experiment</h2></div>
      <p>Loads a model on this machine and measures full-cache synthetic retrieval. Model downloads can be large and use the model provider’s license.</p>
      <form onSubmit={loadModel} className="controls"><label>Model ID<input value={modelId} onChange={e=>setModelId(e.target.value)} /></label><button disabled={busy}>Load model</button></form>
      <form onSubmit={runBenchmark} className="controls"><label>Prompt context tokens<input value={contextLengths} onChange={e=>setContextLengths(e.target.value)} /></label><label>Trials per length<input type="number" min="1" max="20" value={repeats} onChange={e=>setRepeats(Number(e.target.value))}/></label><button disabled={busy || !loadedModel}>Run benchmark</button></form>
      {notice && <div className="notice">{notice}</div>}
    </section>
    <section className="panel"><div><span className="eyebrow">RESEARCH METHODS</span><h2>Compression backends</h2></div><p>The query interface calls NVIDIA KVPress directly. RestoreKV loads only its published adapter for a supported model. No unrelated pruning substitute is enabled.</p><div className="chips"><span>KVzip · {backendStatus.kvzip ?? 'checking'}</span><span>RestoreKV · {backendStatus.restorekv ?? 'checking'}</span><span>Full-cache baseline · available</span></div></section>
    <section className="panel"><div><span className="eyebrow">QUERY AGNOSTIC CACHE</span><h2>Ask multiple questions from one prefill</h2></div><p>Adaptive mode checks available memory and the estimated full-context prefill peak before choosing a backend and retention ratio. It needs the separate KVPress research environment. RestoreKV currently requires Qwen3-8B or Llama-3.1-8B-Instruct. Tensor bytes are reported separately from the requested logical budget.</p>
      <form onSubmit={runResearch} className="research-form"><label>Shared document<textarea value={contextText} onChange={e=>setContextText(e.target.value)} rows={6} required /></label><label>Questions, one per line<textarea value={questionsText} onChange={e=>setQuestionsText(e.target.value)} rows={4} placeholder="What does the document say?" required /></label><div className="controls"><label>Mode<select value={researchMethod} onChange={e=>setResearchMethod(e.target.value as 'adaptive'|'kvzip'|'restorekv')}><option value="adaptive">Adaptive (AMC)</option><option value="kvzip">KVzip</option><option value="restorekv">RestoreKV</option></select></label><label>Expected output tokens<input type="number" min="1" max="4096" step="1" value={researchMaxNewTokens} onChange={e=>setResearchMaxNewTokens(Number(e.target.value))} /></label><label>Retained budget<select value={retention} disabled={researchMethod==='adaptive'} onChange={e=>setRetention(e.target.value)}>{['1','0.5','0.4','0.25','0.2','0.1','0.05'].map(x=><option key={x} value={x}>{Number(x)*100}%</option>)}</select></label><label>Optional AMC memory cap (GiB)<input type="number" min="0.1" step="0.1" placeholder="Use available memory" disabled={researchMethod!=='adaptive'} value={memoryBudgetGiB} onChange={e=>setMemoryBudgetGiB(e.target.value)} /></label><button disabled={busy || !loadedModel}>Choose cache and answer</button></div></form>
      {researchResult && <div className="research-output"><strong>{researchResult.method} · {researchResult.adaptive_decision ? 'AMC selected' : 'manual'} · {Number(researchResult.retention_ratio)*100}% retention</strong><small>{researchResult.adaptive_decision && `Estimated prefill peak ${bytes(researchResult.adaptive_decision.estimated_prefill_peak_bytes)} of ${bytes(researchResult.adaptive_decision.available_bytes)} available · ${researchResult.adaptive_decision.reason} · `}{researchResult.cache_reuse} · {researchResult.context_tokens} context tokens · {bytes(researchResult.original_logical_cache_bytes)} original logical · {bytes(researchResult.reference_cache_tensor_bytes)} reference tensor bytes</small>{(researchResult.answers ?? []).map((answer:string,i:number)=><p key={i}><b>Q{i+1}.</b> {questionsText.split('\n').filter(Boolean)[i]}<br/><b>A.</b> {answer}</p>)}</div>}
    </section>
    <section className="panel"><div><span className="eyebrow">EXPERIMENTS</span><h2>Saved measured results</h2></div>
      {experiments.length === 0 ? <div className="empty">No model benchmarks recorded yet. Results appear here after a run; estimates and simulations are kept separate.</div> : experiments.map((exp, i) => <div className="experiment" key={exp.benchmark_id ?? i}><div><strong>{exp.model_id}</strong><small>{exp.method} · {new Date(exp.started_at).toLocaleString()}</small></div><div className="result-rows">{(exp.context_results ?? []).map((row: AnyRecord) => <span key={row.requested_context_tokens}>{row.requested_context_tokens} requested / {row.mean_actual_prompt_tokens} actual tokens · {row.exact_retrieval_accuracy * 100}% retrieval · {row.mean_end_to_end_seconds.toFixed(2)} s</span>)}</div></div>)}
    </section>
    {chartData.length > 0 && <section className="panel"><div><span className="eyebrow">MEASURED PERFORMANCE</span><h2>Throughput and retrieval versus actual prompt size</h2></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartData}><CartesianGrid stroke="#23313e"/><XAxis dataKey="context" stroke="#8290a0"/><YAxis yAxisId="left" stroke="#62e6b4"/><YAxis yAxisId="right" orientation="right" domain={[0,100]} stroke="#8c9bec"/><Tooltip contentStyle={{background:'#111923',border:'1px solid #2a3948'}}/><Legend/><Line yAxisId="left" type="monotone" dataKey="throughput" name="output tokens/s" stroke="#62e6b4"/><Line yAxisId="right" type="monotone" dataKey="accuracy" name="exact retrieval %" stroke="#8c9bec"/></LineChart></ResponsiveContainer></div></section>}
    <footer>MemFlow AI <span>· Simulator outputs are labeled. Measured results are stored in SQLite.</span></footer>
  </main>;
}
createRoot(document.getElementById('root')!).render(<App/>);
