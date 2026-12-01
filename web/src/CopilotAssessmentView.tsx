import {useEffect,useState} from 'react';
import {researchAssessment,type CopilotAssessment} from './api';
export default function CopilotAssessmentView({projectId,token,runId,status,onInspect}:{projectId:string;token:string;runId:string;status:string;onInspect:(step:string)=>void}){
 const [data,setData]=useState<CopilotAssessment|null>(null),[error,setError]=useState('');
 useEffect(()=>{let disposed=false;setData(null);setError('');researchAssessment(projectId,token,runId).then(v=>{if(!disposed)setData(v);}).catch(e=>{if(!disposed)setError(e instanceof Error?e.message:String(e));});return()=>{disposed=true;};},[projectId,token,runId,status]);
 return <section className="research-step" aria-label="Scientific analysis findings">
 <strong>Analysis findings</strong>
 {error&&<p role="alert">{error}</p>}
 {!data&&!error&&<p>Verifying analysis evidence…</p>}
 {data&&<><p>{data.completed_steps}/{data.planned_steps} completed analyses · {data.execution_status}</p>
 <p>Independent accuracy: {data.accuracy_status.replaceAll('_',' ')}</p>
 {data.criteria.map(h=><p key={h.id}>{h.statement} — {h.status.replaceAll('_',' ')}</p>)}
 {data.unresolved.length>0&&<p>Unresolved: {data.unresolved.map(x=>x.step+' ('+x.status+')').join(', ')}</p>}
 {data.adaptive_comparison&&<section aria-label="Adaptive predictor comparison"><strong>Method comparison · {data.adaptive_comparison.status.replaceAll('_',' ')}</strong><p>{data.adaptive_comparison.reason}</p>
 {data.adaptive_comparison.candidates.map(c=><div key={c.step}><button type="button" onClick={()=>onInspect(c.step)}>{c.predictor}{c.step===data.adaptive_comparison?.preferred_step?' · exploratory preference':''}</button><p>Held-out skill: {c.cv_skill.toFixed(4)} · RMSE: {c.cv_rmse.toPrecision(5)}</p></div>)}<p>{data.adaptive_comparison.qualification}</p></section>}
 {data.controlled_experiment&&<section aria-label="Controlled experiment comparison"><strong>Controlled experiment · {data.controlled_experiment.status.replaceAll('_',' ')}</strong>
 <p>{data.controlled_experiment.family.replaceAll('_',' ')} · {data.controlled_experiment.metric.replaceAll('_',' ')} ({data.controlled_experiment.unit})</p>
 <p>{data.controlled_experiment.reason}</p>
 {data.controlled_experiment.valid_pixels!==undefined&&<p>Common valid pixels: {data.controlled_experiment.valid_pixels.toLocaleString()}</p>}
 {data.controlled_experiment.candidates.map(c=><div key={c.step}><button type="button" onClick={()=>onInspect(c.step)}>{c.level}{c.level===data.controlled_experiment?.reference_level?' · reference':''}</button><p>Value: {c.value.toPrecision(6)} · Difference from reference: {c.difference_from_reference.toPrecision(6)}</p></div>)}
 <p>{data.controlled_experiment.qualification}</p></section>}
 {data.factorial_experiment&&<section aria-label="Factorial experiment comparison"><strong>Factorial experiment · {data.factorial_experiment.status.replaceAll('_',' ')}</strong>
 <p>{data.factorial_experiment.metric.replaceAll('_',' ')} ({data.factorial_experiment.unit})</p><p>{data.factorial_experiment.reason}</p>
 {data.factorial_experiment.valid_pixels!==undefined&&<p>Common valid pixels: {data.factorial_experiment.valid_pixels.toLocaleString()}</p>}
 {data.factorial_experiment.arms.map(a=><div key={a.step}><button type="button" onClick={()=>onInspect(a.step)}>{Object.entries(a.levels).map(([k,v])=>k.replaceAll('_',' ')+': '+v).join(' · ')}</button><p>Value: {a.value.toPrecision(6)}</p></div>)}
 {data.factorial_experiment.contrasts&&<><dl>{Object.entries(data.factorial_experiment.contrasts.main_effects).map(([k,v])=><div key={k}><dt>Main effect · {k.replaceAll('_',' ')}</dt><dd>{v.toPrecision(6)}</dd></div>)}<div><dt>Interaction · difference of differences</dt><dd>{data.factorial_experiment.contrasts.interaction_difference_of_differences.toPrecision(6)}</dd></div></dl>
 <details><summary>Conditional effects</summary>{Object.entries(data.factorial_experiment.contrasts.simple_effects).map(([k,rows])=><div key={k}><strong>{k.replaceAll('_',' ')}</strong>{rows.map((r,i)=><p key={i}>{Object.entries(r.at).map(([key,value])=>key.replaceAll('_',' ')+': '+value).join(' · ')} — {r.difference.toPrecision(6)}</p>)}</div>)}</details></>}
 <p>{data.factorial_experiment.qualification}</p>{data.factorial_experiment.next_action&&<p>{data.factorial_experiment.next_action}</p>}</section>}
 {data.findings.map(f=><details key={f.step}><summary>{f.step.replaceAll('_',' ')} · {f.kind.replaceAll('_',' ')}</summary>
 <p>{f.statement}</p>{f.diagnostics&&<section aria-label={f.step+' applicability diagnostics'}><p>Applicability: {f.diagnostics.applicability.replaceAll('_',' ')}</p><p>Numerical resolution: {f.diagnostics.numerical_resolution.replaceAll('_',' ')} · Predictive skill: {f.diagnostics.predictive_skill.replaceAll('_',' ')}</p>{f.diagnostics.flags.map(flag=><div key={flag.code}><p>{flag.message}</p><p>{flag.next_action}</p></div>)}<p>{f.diagnostics.qualification}</p></section>}<dl>{f.facts.map(x=><div key={x.metric}><dt>{x.metric.replaceAll('_',' ')}</dt><dd>{x.value.toLocaleString(undefined,{maximumFractionDigits:6})}</dd></div>)}</dl>
 {f.limitations.map((l,j)=><p key={j}>{l}</p>)}<p><strong>Next:</strong> {f.next_action}</p>
 <button type="button" onClick={()=>onInspect(f.step)}>Inspect evidence</button></details>)}
 <p>{data.qualification}</p></>}
 </section>;
}
