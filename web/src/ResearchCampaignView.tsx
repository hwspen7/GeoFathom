import {useEffect,useRef,useState} from 'react';
import {reviewResearchCampaign,approveResearchCampaign,type ResearchCampaign,type ResearchRun} from './api';

export default function ResearchCampaignView(p:{projectId:string;token:string;runId:string;disabled:boolean;onCreated:(run:ResearchRun)=>void}){
 const [data,setData]=useState<ResearchCampaign|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState('');
 const alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 async function review(){
   setBusy(true);setError('');setData(null);
   try{const result=await reviewResearchCampaign(p.projectId,p.token,p.runId);if(alive.current)setData(result);}
   catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}
   finally{if(alive.current)setBusy(false);}
 }
 async function approve(){
   if(!data?.proposal)return;
   setBusy(true);setError('');
   try{const run=await approveResearchCampaign(p.projectId,p.token,p.runId,data.proposal.plan_sha256);
       if(alive.current)p.onCreated(run);}
   catch(e){if(alive.current){setError(e instanceof Error?e.message:String(e));setData(null);}}
   finally{if(alive.current)setBusy(false);}
 }
 return <section aria-label="Adaptive scientific campaign" className="research-step">
  <strong>Adaptive scientific campaign</strong>
  <p>Evaluate verified factorial evidence and propose bounded midpoint refinement. Completed jobs are reused; every new round needs approval.</p>
  <button type="button" disabled={p.disabled||busy} onClick={()=>void review()}>Review campaign evidence</button>
  {error&&<p role="alert">{error}</p>}
  {data&&<><p role="status">{data.status.replaceAll('_',' ')}</p><p>{data.reason}</p>
    <p>Planned jobs: {data.total_planned_jobs}/{data.max_total_jobs} · remaining {data.remaining_jobs}</p>
    {data.axis&&<p>Refinement axis: {data.axis.replaceAll('_',' ')} · tolerance {data.tolerance} {data.unit}</p>}
    {data.midpoint_residuals&&<p>Midpoint residuals: {data.midpoint_residuals.map(v=>v.toPrecision(6)).join(' · ')}</p>}
    {data.local_residuals&&<p>Local residuals: {data.local_residuals.map(v=>v.toPrecision(6)).join(' · ')}</p>}
    {data.next_steps.map(s=><div key={s.id}><strong>{s.id} · {s.tool}</strong><pre>{JSON.stringify(s.params,null,2)}</pre></div>)}
    {data.proposal&&<button type="button" disabled={p.disabled||busy} onClick={()=>void approve()}>Approve next campaign round</button>}
    {data.child_run_id&&<p>Existing child run: {data.child_run_id}</p>}
    <p>{data.qualification}</p>
  </>}
 </section>;
}
