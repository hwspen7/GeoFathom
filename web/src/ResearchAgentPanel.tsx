import {useEffect,useState,useRef} from 'react';
import {listImagery,getVisionModels,proposeResearch,approveResearch,researchRuns,researchRun,researchAction,researchReport,downloadResearchReport,getGISJob,downloadBuildingArtifact,type RasterAsset,type VisionModel,type ResearchContext,type ResearchProposal,type ResearchPreset,type ResearchRun} from './api';

interface Props {
 projectId:string|null;modelId:string;area:GeoJSON.Geometry|null;
 imageId:string|null;demId:string|null;onPreview:(value:GeoJSON.Geometry[])=>void;
}
const terminal=(status:string)=>['completed','failed','cancelled'].includes(status);
const message=(error:unknown)=>error instanceof Error?error.message:String(error);
function saveJson(data:unknown,name:string){
 const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=name;
 document.body.appendChild(a);a.click();a.remove();window.setTimeout(()=>URL.revokeObjectURL(url),1000);
}
export default function ResearchAgentPanel(p:Props){
 const [open,setOpen]=useState(false),[question,setQuestion]=useState(''),[token,setToken]=useState('');
 const [preset,setPreset]=useState<ResearchPreset|''>(''),[models,setModels]=useState<VisionModel[]>([]),[assets,setAssets]=useState<RasterAsset[]>([]);
 const [modelIds,setModelIds]=useState<string[]>([]),[image,setImage]=useState(''),[dem,setDem]=useState(''),[after,setAfter]=useState('');
 const [reference,setReference]=useState(''),[referenceConfirmed,setReferenceConfirmed]=useState(false),[memory,setMemory]=useState('64');
 const [meter,setMeter]=useState(false),[spectral,setSpectral]=useState(false),[index,setIndex]=useState<'ndvi'|'ndwi'>('ndvi'),[first,setFirst]=useState('4'),[second,setSecond]=useState('3');
 const [proposal,setProposal]=useState<ResearchProposal|null>(null),[approvedInput,setApprovedInput]=useState<{question:string;context:ResearchContext}|null>(null);
 const [run,setRun]=useState<ResearchRun|null>(null),[history,setHistory]=useState<{id:string;status:string;created_at:string}[]>([]);
 const [busy,setBusy]=useState(false),[paused,setPaused]=useState(false),[error,setError]=useState('');
 const alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 useEffect(()=>{
   if(!open)return;
   let disposed=false;
   Promise.all([listImagery(),getVisionModels()]).then(([a,m])=>{
     if(!disposed){setAssets(a);setModels(m.models.filter(x=>x.task==='building_extraction'));}
   }).catch(e=>{if(!disposed)setError(message(e));});
   return()=>{disposed=true;};
 },[open]);
 useEffect(()=>{setImage(p.imageId??'');},[p.imageId]);
 useEffect(()=>{setDem(p.demId??'');setMeter(false);},[p.demId]);
 useEffect(()=>{
   if(!p.projectId||!token||!run||terminal(run.status)||paused||busy)return;
   let disposed=false;
   const timer=window.setTimeout(()=>{
     researchAction(p.projectId!,token,run.id,'advance').then(value=>{if(!disposed)setRun(value);})
       .catch(e=>{if(!disposed){setPaused(true);setError(message(e));}});
   },750);
   return()=>{disposed=true;window.clearTimeout(timer);};
 },[p.projectId,token,run,paused,busy]);
 async function perform(action:()=>Promise<void>){
   setBusy(true);setError('');
   try{await action();}catch(e){if(alive.current)setError(message(e));}
   finally{if(alive.current)setBusy(false);}
 }
 function context():ResearchContext {
   if(!p.area||!['Polygon','MultiPolygon'].includes(p.area.type))throw new Error('Select or draw a polygon study area.');
   return {area:structuredClone(p.area),image_id:image||null,dem_id:dem||null,after_image_id:after||null,
     dem_meters_confirmed:meter,model_ids:modelIds.slice(),
     spectral_bands:spectral?{index,first_band:Number(first),second_band:Number(second)}:null,
     full_image_spectral_confirmed:spectral,reference_layer_id:reference||null,
     reference_complete_confirmed:referenceConfirmed,memory_mb:Number(memory)};
 }
 function invalidate(){setProposal(null);setApprovedInput(null);}
 const validArea=p.area&&['Polygon','MultiPolygon'].includes(p.area.type);
 const ready=Boolean(p.projectId&&token&&validArea&&question.trim().length>=2&&!busy);
 return <details className="professional-panel research-agent" open={open} onToggle={e=>setOpen(e.currentTarget.open)}>
   <summary>Research Agent</summary>
   <section aria-label="Research agent" className="professional-form">
    <p className="project-hint">Build and approve a scientific plan before executing real GIS jobs. Cloud planning receives the question and capability flags, not coordinates or imagery.</p>
    <label>Operator token<input aria-label="Research operator token" type="password" autoComplete="off" value={token} onChange={e=>{setToken(e.target.value);setPaused(true);}}/></label>
    <label>Research question<textarea aria-label="Research question" rows={3} maxLength={2000} value={question} onChange={e=>{setQuestion(e.target.value);invalidate();}}/></label>
    <label>Planning<select aria-label="Research planning mode" value={preset} onChange={e=>{setPreset(e.target.value as ResearchPreset|'');invalidate();}}>
      <option value="">Selected language model</option><option value="vector_review">Project vector review</option>
      <option value="site_assessment">Site assessment (DEM)</option><option value="building_inventory">Building candidate inventory</option>
      <option value="change_detection">Spectral change study</option>
    </select></label>
    <p>{validArea?'Selected polygon will be frozen at planning.':'Select a polygon study area on the map.'}</p>
    <label>Image<select aria-label="Research image" value={image} onChange={e=>{setImage(e.target.value);invalidate();}}>
      <option value="">None</option>{assets.map(a=><option key={a.id} value={a.id}>{a.name}</option>)}
    </select></label>
    <label>DEM<select aria-label="Research DEM" value={dem} onChange={e=>{setDem(e.target.value);setMeter(false);invalidate();}}>
      <option value="">None</option>{assets.filter(a=>a.bands===1).map(a=><option key={a.id} value={a.id}>{a.name}</option>)}
    </select></label>
    <label className="gis-check"><input type="checkbox" checked={meter} onChange={e=>{setMeter(e.target.checked);invalidate();}}/> Confirm DEM elevations in meters</label>
    <label>After image<select aria-label="Research after image" value={after} onChange={e=>{setAfter(e.target.value);invalidate();}}>
      <option value="">None</option>{assets.filter(a=>a.id!==image).map(a=><option key={a.id} value={a.id}>{a.name}</option>)}
    </select></label>
    <label className="gis-check"><input type="checkbox" checked={spectral} onChange={e=>{setSpectral(e.target.checked);invalidate();}}/> Confirm spectral bands and full-image scope</label>
    {spectral&&<><label>Index<select value={index} onChange={e=>{setIndex(e.target.value as 'ndvi'|'ndwi');invalidate();}}><option value="ndvi">NDVI</option><option value="ndwi">NDWI</option></select></label>
      <label>First band<input type="number" min={1} max={64} value={first} onChange={e=>{setFirst(e.target.value);invalidate();}}/></label>
      <label>Second band<input type="number" min={1} max={64} value={second} onChange={e=>{setSecond(e.target.value);invalidate();}}/></label></>}
    <label>Reference layer ID (optional)<input aria-label="Research reference layer ID" value={reference} onChange={e=>{setReference(e.target.value);setReferenceConfirmed(false);invalidate();}}/></label>
    {reference&&<label className="gis-check"><input type="checkbox" checked={referenceConfirmed} onChange={e=>{setReferenceConfirmed(e.target.checked);invalidate();}}/> Confirm intended reference completeness</label>}
    <label>Raster memory budget (MiB)<select value={memory} onChange={e=>{setMemory(e.target.value);invalidate();}}>{[32,64,128,256,512].map(v=><option key={v} value={v}>{v}</option>)}</select></label>
    {models.length>0&&<fieldset><legend>Approved building models (selection order = preference)</legend>{models.map(m=><label key={m.id} className="gis-check"><input type="checkbox" checked={modelIds.includes(m.id)} disabled={modelIds.length>=4&&!modelIds.includes(m.id)} onChange={e=>{setModelIds(old=>e.target.checked?[...old,m.id]:old.filter(id=>id!==m.id));invalidate();}}/>{m.id}</label>)}</fieldset>}
    <button type="button" disabled={!ready} onClick={()=>void perform(async()=>{
      const input={question:question.trim(),context:context()};
      const value=await proposeResearch(p.projectId!,token,input.question,input.context,p.modelId,preset||null);
      if(alive.current){setApprovedInput(input);setProposal(value);}
    })}>Propose research plan</button>
    {proposal&&approvedInput&&<section aria-label="Proposed research plan">
      <h4>{proposal.plan.title}</h4>
      <p>Review the frozen input identities, parameters and prerequisites before approval.</p>
      <ol>{proposal.plan.steps.map(s=><li key={s.id}><strong>{s.id} · {s.tool}</strong><p>{s.depends_on.length?'After: '+s.depends_on.join(', '):'Independent root'}</p><pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{JSON.stringify(s.params,null,2)}</pre></li>)}</ol>
      <details><summary>Frozen input manifest</summary><pre style={{maxHeight:220,overflow:'auto',whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{JSON.stringify(proposal.context,null,2)}</pre></details>
      <button type="button" disabled={busy||Boolean(run&&!terminal(run.status))} onClick={()=>void perform(async()=>{
        const value=await approveResearch(p.projectId!,token,approvedInput.question,approvedInput.context,proposal);
        if(alive.current){setRun(value);setPaused(false);invalidate();}
      })}>Approve and execute research</button>
    </section>}
    <button type="button" disabled={!p.projectId||!token||busy} onClick={()=>void perform(async()=>{const r=await researchRuns(p.projectId!,token);if(alive.current)setHistory(r.runs);})}>Load previous research runs</button>
    {history.length>0&&<label>Saved run<select aria-label="Saved research run" value={run?.id??''} onChange={e=>{const id=e.target.value;if(id)void perform(async()=>{const value=await researchRun(p.projectId!,token,id);if(alive.current){setRun(value);setPaused(false);}});}}>
      <option value="">Select run</option>{history.map(r=><option value={r.id} key={r.id}>{r.created_at} · {r.status}</option>)}</select></label>}
    {run&&<section aria-label="Research execution">
      <h4>{run.plan.title}</h4><p role="status">Research status: {run.status}</p>
      <progress max={1} value={run.progress} aria-label="Research progress"/>
      {run.plan.steps.map(s=>{const node=run.steps[s.id];return <div key={s.id} className="project-hint">
        <strong>{s.id} · {node.status}</strong><span> · attempt {node.attempt}</span>
        {node.error&&<p role="alert">{node.error}</p>}
        {node.metrics&&<dl>{Object.entries(node.metrics).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{Number(v).toLocaleString(undefined,{maximumFractionDigits:4})}</dd></div>)}</dl>}
        {node.limitations?.map((x,i)=><p key={i}>{x}</p>)}
        {node.status==='completed'&&['spatial_select','building_extraction','spectral_index','spectral_change'].includes(s.tool)&&
          <button type="button" disabled={busy} onClick={()=>void perform(async()=>{
           const job=await getGISJob(p.projectId!,node.job_id);
           const data=job.result as {features?:GeoJSON.Feature[];results?:{geometry:GeoJSON.Geometry}[]};
           if(alive.current)p.onPreview((data.features??data.results??[]).map(f=>f.geometry).filter((g):g is GeoJSON.Geometry=>Boolean(g)));
          })}>Preview {s.id} on map</button>}
        {node.status==='completed'&&<button type="button" disabled={busy} onClick={()=>void perform(async()=>{
           const evidence=await getGISJob(p.projectId!,node.job_id);
           if(alive.current)saveJson(evidence,'research-step-'+s.id+'.json');
        })}>Download {s.id} evidence</button>}
        {node.artifacts?.map(a=><button type="button" key={a} disabled={busy} onClick={()=>void perform(()=>downloadBuildingArtifact(p.projectId!,node.job_id,a))}>Download {a}</button>)}
      </div>;})}
      {!terminal(run.status)&&<><button type="button" disabled={busy} onClick={()=>void perform(async()=>{const value=await researchAction(p.projectId!,token,run.id,'cancel');if(alive.current){setRun(value);setPaused(false);}})}>Cancel research</button>
        {paused&&<button type="button" disabled={busy} onClick={()=>{setError('');setPaused(false);}}>Resume execution</button>}</>}
      {run.status==='failed'&&<button type="button" disabled={busy} onClick={()=>void perform(async()=>{const value=await researchAction(p.projectId!,token,run.id,'retry');if(alive.current){setRun(value);setPaused(false);}})}>Retry failed steps</button>}
      <button type="button" disabled={busy} onClick={()=>void perform(async()=>{const report=await researchReport(p.projectId!,token,run.id);if(alive.current)saveJson(report,'research-'+run.id+'.json');})}>Download research report</button>
      <button type="button" disabled={busy} onClick={()=>void perform(()=>downloadResearchReport(p.projectId!,token,run.id,'markdown'))}>Download Markdown report</button>
      <button type="button" disabled={busy} onClick={()=>void perform(()=>downloadResearchReport(p.projectId!,token,run.id,'csv'))}>Download scientific metrics CSV</button>
    </section>}
    {error&&<p role="alert">{error}</p>}
   </section>
 </details>;
}
