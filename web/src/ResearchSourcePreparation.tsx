import {useState,useEffect,useRef} from 'react';
import {previewResearchSources,acquireResearchSources,type ResearchPlan,type ResearchContext,type ResearchSourceRequest,type ResearchSourcePreview,type ResearchSourceResult} from './api';
interface Props {projectId:string;token:string;question:string;plan:ResearchPlan;getContext:()=>ResearchContext;onPrepared:(result:ResearchSourceResult,input:ResearchSourceRequest)=>Promise<void>;disabled:boolean}
export default function ResearchSourcePreparation(p:Props){
 const [resolution,setResolution]=useState(''),[start,setStart]=useState(''),[end,setEnd]=useState('');
 const [afterStart,setAfterStart]=useState(''),[afterEnd,setAfterEnd]=useState(''),[afterItem,setAfterItem]=useState('');
 const [preview,setPreview]=useState<ResearchSourcePreview|null>(null),[input,setInput]=useState<ResearchSourceRequest|null>(null);
 const [item,setItem]=useState(''),[approved,setApproved]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState('');
 const [result,setResult]=useState<ResearchSourceResult|null>(null);
 const alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 const reset=()=>{setPreview(null);setInput(null);setApproved(false);setItem('');setAfterItem('');setResult(null);};
 const optical=preview?.actions.find(a=>['single_optical_scene','paired_optical_scenes'].includes(a.mode)&&a.status==='candidates_found');
 const canAcquire=Boolean(preview&&!preview.conflicts.length&&preview.actions.some(a=>a.status==='ready_for_download_approval'||a.status==='candidates_found')&&(!optical||item)&&(!optical?.pairs||optical.pairs.some(pair=>pair.before===item&&pair.after===afterItem)));
 async function discover(){
   setBusy(true);setError('');reset();
   try{
     const data:ResearchSourceRequest={question:p.question,plan:p.plan,context:p.getContext(),dem_resolution_m:resolution?Number(resolution):null,optical_start:start||null,optical_end:end||null,optical_after_start:afterStart||null,optical_after_end:afterEnd||null,minimum_valid_fraction:.95};
     const found=await previewResearchSources(p.projectId,p.token,data);
     if(alive.current){setInput(data);setPreview(found);}
   }catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{if(alive.current)setBusy(false);}
 }
 async function acquire(){
   if(!preview||!input||!approved)return;
   setBusy(true);setError('');
   try{
     if(JSON.stringify(p.getContext())!==JSON.stringify(input.context))throw new Error('Research inputs changed; discover again.');
     const value=await acquireResearchSources(p.projectId,p.token,input,preview,item||null,afterItem||null);
     if(alive.current){setResult(value);setApproved(false);await p.onPrepared(value,input);}
   }catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{if(alive.current)setBusy(false);}
 }
 return <section aria-label="Plan-bound source preparation" className="research-step">
   <strong>Prepare scientific data</strong>
   <label>Elevation source<select value={resolution} disabled={busy||p.disabled} onChange={e=>{setResolution(e.target.value);reset();}}>
     <option value="">No elevation download requested</option><option value="1">3DEP bare-earth · 1 m requested grid</option><option value="3">3DEP bare-earth · 3 m requested grid</option><option value="10">3DEP bare-earth · 10 m requested grid</option><option value="30">Copernicus DSM · 30 m</option><option value="90">Copernicus DSM · 90 m</option>
   </select></label>
   <label>Optical start date<input type="date" value={start} disabled={busy||p.disabled} onChange={e=>{setStart(e.target.value);reset();}}/></label>
   <label>Optical end date<input type="date" value={end} disabled={busy||p.disabled} onChange={e=>{setEnd(e.target.value);reset();}}/></label>
   {p.plan.steps.some(s=>s.tool==='optical_change')&&<>
     <label>After interval start<input type="date" value={afterStart} disabled={busy||p.disabled} onChange={e=>{setAfterStart(e.target.value);reset();}}/></label>
     <label>After interval end<input type="date" value={afterEnd} disabled={busy||p.disabled} onChange={e=>{setAfterEnd(e.target.value);reset();}}/></label>
   </>}
   <button type="button" disabled={busy||p.disabled} onClick={()=>void discover()}>Discover required sources</button>
   {preview&&<>
     {preview.actions.map(a=><div key={a.role}><strong>{a.role.replaceAll('_',' ')}</strong> · {a.status.replaceAll('_',' ')}{a.reason&&<p>{a.reason}</p>}{a.band_roles&&<p>Bands: {a.band_roles.join(', ')} · QA: SCL</p>}</div>)}
     {preview.conflicts.map(x=><p key={x}>{x}</p>)}
     {optical&&<label>Reviewed calibrated scene<select value={item} disabled={busy||p.disabled} onChange={e=>{setItem(e.target.value);setApproved(false);}}>
       <option value="">Select acquisition</option>{optical.candidates?.map(c=><option key={c.id} value={c.id}>{c.acquisition_day_utc} · {c.id} · {c.reported_cloud_percent}% reported cloud</option>)}
     </select></label>}
     {optical?.mode==='paired_optical_scenes'&&<label>Reviewed after scene<select value={afterItem} disabled={busy||p.disabled} onChange={e=>{setAfterItem(e.target.value);setApproved(false);}}>
       <option value="">Select distinct later acquisition</option>{optical.after_candidates?.filter(c=>optical.pairs?.some(pair=>pair.before===item&&pair.after===c.id)).map(c=><option key={c.id} value={c.id}>{c.acquisition_day_utc} · {c.id} · {c.reported_cloud_percent}% reported cloud</option>)}
     </select></label>}
     {canAcquire&&<><label><input type="checkbox" checked={approved} disabled={busy||p.disabled} onChange={e=>setApproved(e.target.checked)}/> Approve these source downloads, physical data semantics and unchanged AOI.</label>
       <button type="button" disabled={!approved||busy||p.disabled} onClick={()=>void acquire()}>Acquire and validate sources</button></>}
   </>}
   {result&&<p>Source preparation: {result.assessment.status.replaceAll('_',' ')}. Scientific execution still requires approval.</p>}
   {error&&<p role="alert">{error}</p>}
 </section>;
}
