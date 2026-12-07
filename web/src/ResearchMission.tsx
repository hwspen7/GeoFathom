import {useEffect,useRef,useState} from 'react';
import {locateMission,designMission,sealMission,approveResearch,auditMission,reviewMission,type MissionRequest,type MissionLocation,type MissionDesign,type MissionPlace,type MissionAudit,type MissionReview,type ResearchContext,type ResearchProposal,type ResearchRun} from './api';
import ResearchSourcePreparation from './ResearchSourcePreparation';

interface Props {projectId:string;token:string;modelId:string;question:string;getContext:()=>ResearchContext;hasArea:boolean;disabled:boolean;onRun:(run:ResearchRun)=>void;onPreview:(area:GeoJSON.Geometry[])=>void}
export default function ResearchMission(p:Props){
 const [expanded,setExpanded]=useState(false),[useArea,setUseArea]=useState(p.hasArea),[radius,setRadius]=useState('');
 const [location,setLocation]=useState<MissionLocation|null>(null),[input,setInput]=useState<MissionRequest|null>(null),[place,setPlace]=useState<MissionPlace|null>(null);
 const [design,setDesign]=useState<MissionDesign|null>(null),[ctx,setCtx]=useState<ResearchContext|null>(null),[proposal,setProposal]=useState<ResearchProposal|null>(null);
 const [busy,setBusy]=useState(false),[error,setError]=useState(''),[diagnostic,setDiagnostic]=useState('');
 const approval=useRef<string|null>(null),alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 function clear(){setLocation(null);setInput(null);setPlace(null);setDesign(null);setCtx(null);setProposal(null);approval.current=null;setDiagnostic('');}
 async function work(fn:()=>Promise<void>){setBusy(true);setError('');try{await fn();}catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{if(alive.current)setBusy(false);}}
 async function locate(){await work(async()=>{clear();
   const body:MissionRequest={question:p.question.trim(),model_id:p.modelId||null,context:useArea?p.getContext():null,radius_m:useArea||!radius?null:Number(radius)};
   const result=await locateMission(p.projectId,p.token,body);
   if(alive.current){setLocation(result);setInput(body);}
 });}
 async function plan(){if(!input||!location)return;await work(async()=>{
   const result=await designMission(p.projectId,p.token,input,location,place);
   if(alive.current){setDesign(result);setCtx(result.context);setProposal(null);}
 });}
 async function seal(){if(!input||!ctx||!design?.design.plan)return;await work(async()=>{
   const result=await sealMission(p.projectId,p.token,input.question,ctx,design.design.plan!);
   if(alive.current){setProposal(result.proposal);setDiagnostic(result.assessment?.diagnostic??result.assessment?.status??'');approval.current=null;}
 });}
 async function approve(){if(!input||!ctx||!proposal)return;await work(async()=>{
   approval.current??=crypto.randomUUID();
   const run=await approveResearch(p.projectId,p.token,input.question,ctx,proposal,approval.current);
   if(alive.current){p.onRun(run);setProposal(null);}
 });}
 const blocked=busy||p.disabled;
 return <section className="research-step" aria-label="Autonomous research mission">
   <button type="button" onClick={()=>setExpanded(v=>!v)} aria-expanded={expanded}>Autonomous research mission</button>
   {expanded&&<>
     <label><input type="checkbox" checked={useArea} disabled={blocked||!p.hasArea} onChange={e=>{setUseArea(e.target.checked);clear();}}/>Use selected map area and approved assets</label>
     {!useArea&&<label>Explicit study radius (m, optional for mapped boundaries)<input type="number" min={50} max={1000000} value={radius} disabled={blocked} onChange={e=>{setRadius(e.target.value);clear();}}/></label>}
     <button type="button" disabled={blocked||p.question.trim().length<2} onClick={()=>void locate()}>Resolve study area</button>
     {location&&<><p>{location.stage.replaceAll('_',' ')}</p>{location.clarification&&<p>{location.clarification}</p>}
       {location.blocked.map(x=><p key={x.place_id}>{x.name}: {x.reason}</p>)}
       {location.candidates.map(c=><label key={c.place_id}><input type="radio" name="mission-place" checked={place?.place_id===c.place_id} disabled={blocked} onChange={()=>{setPlace(c);setDesign(null);setCtx(null);setProposal(null);p.onPreview([c.area]);}}/>{c.name} · {c.scope.replaceAll('_',' ')} · {c.source}</label>)}
       <button type="button" disabled={blocked||location.stage!=='area_review'||(!input?.context&&!place)} onClick={()=>void plan()}>Confirm area and design research</button>
     </>}
     {design&&<><p>{design.design.status}</p>{design.design.clarification&&<p>{design.design.clarification}</p>}
       {design.design.plan&&ctx&&<>
         <strong>{design.design.plan.title}</strong>
         {design.design.plan.steps.map(s=><div key={s.id}>{s.id}: {s.tool.replaceAll('_',' ')} {s.depends_on.length?' ← '+s.depends_on.join(', '):''}<pre>{JSON.stringify(s.params,null,2)}</pre></div>)}
         {design.design.assessment?.conflicts.map(c=><p key={c}>{c}</p>)}
         <ResearchSourcePreparation projectId={p.projectId} token={p.token} question={input!.question} plan={design.design.plan} getContext={()=>ctx} disabled={blocked} onPrepared={async r=>{setCtx(r.context);setProposal(null);setDiagnostic(r.assessment.status);}}/>
         <button type="button" disabled={blocked} onClick={()=>void seal()}>Verify inputs and seal scientific plan</button>
       </>}
     </>}
     {diagnostic&&<p role="status">{diagnostic}</p>}
     {proposal&&<><p>Verified plan: {proposal.plan_sha256}</p><button type="button" disabled={blocked} onClick={()=>void approve()}>Approve and execute mission</button></>}
     {error&&<p role="alert">{error}</p>}
   </>}
 </section>;
}

export function MissionResults(p:{projectId:string;token:string;runId:string;modelId:string;question:string}){
 const [audit,setAudit]=useState<MissionAudit|null>(null),[review,setReview]=useState<MissionReview|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState('');
 async function work(fn:()=>Promise<void>){setBusy(true);setError('');try{await fn();}catch(e){setError(e instanceof Error?e.message:String(e));}finally{setBusy(false);}}
 return <section className="research-step" aria-label="Mission quality audit">
   <button type="button" disabled={busy} onClick={()=>void work(async()=>setAudit(await auditMission(p.projectId,p.token,p.runId)))}>Audit scientific evidence</button>
   <button type="button" disabled={busy||!p.question} onClick={()=>void work(async()=>{const r=await reviewMission(p.projectId,p.token,p.runId,p.question,p.modelId);setReview(r);setAudit(r.audit);})}>Review results and select figures</button>
   {audit&&<><p>{audit.steps.filter(s=>s.verified).length}/{audit.steps.length} verified steps</p><p>{audit.qualification}</p></>}
   {review?.interpretation&&<><p>{review.interpretation.facts.length} verified observations</p><pre>{review.interpretation.markdown}</pre></>}
   {review?.synthesis_markdown&&<details><summary>Scientific synthesis</summary><pre>{review.synthesis_markdown}</pre></details>}
   {review?.figures&&<p>{review.figures.recommended.length} verified additional figures; {review.figures.blocked.length} blocked.</p>}
   {error&&<p role="alert">{error}</p>}
 </section>;
}
