import {useEffect,useRef,useState} from 'react';
import {recommendResultFigures,renderScientificSupplement,type EvidenceFigureRecommendations,type EvidenceFigureRecommendation,type ScientificFigureFormat} from './api';
interface Props {projectId:string;token:string;runId:string;modelId:string;question:string}
export default function ResearchEvidenceFigures(p:Props){
 const [question,setQuestion]=useState(p.question),[result,setResult]=useState<EvidenceFigureRecommendations|null>(null);
 const [busy,setBusy]=useState(false),[error,setError]=useState('');
 const alive=useRef(true);useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 async function select(){
   setBusy(true);setError('');setResult(null);
   try{const r=await recommendResultFigures(p.projectId,p.token,p.runId,question.trim(),p.modelId);if(alive.current)setResult(r);}
   catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{if(alive.current)setBusy(false);}
 }
 async function download(row:EvidenceFigureRecommendation,format:ScientificFigureFormat){
   setBusy(true);setError('');
   try{
     const value=await renderScientificSupplement(p.projectId,p.token,p.runId,row.source_step,row.kind,format);
     if(value.sourceHash!==row.source_output_sha256)throw new Error('Verified figure source changed.');
     const href=URL.createObjectURL(value.blob);const link=document.createElement('a');link.href=href;
     link.download=row.kind+(format==='transparent_svg'?'-transparent.svg':'.'+format);
     document.body.appendChild(link);link.click();link.remove();window.setTimeout(()=>URL.revokeObjectURL(href),1000);
   }catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{if(alive.current)setBusy(false);}
 }
 return <section aria-label="Evidence-driven scientific figures" className="research-step">
   <strong>Evidence-driven figure selection</strong>
   <label>Scientific question<textarea value={question} onChange={e=>setQuestion(e.target.value)} disabled={busy} maxLength={2000}/></label>
   <button type="button" disabled={busy||question.trim().length<2} onClick={()=>void select()}>Select and verify additional figures</button>
   {result&&<>
     <p>{result.recommended.length} verified figures · {result.blocked.length} blocked · {result.candidate_count} candidates</p>
     {result.recommended.map(row=><div key={row.source_step+row.kind}><strong>{row.title}</strong><p>{row.caption}</p>
       <button type="button" disabled={busy} onClick={()=>void download(row,'png')}>PNG</button>
       <button type="button" disabled={busy} onClick={()=>void download(row,'transparent_svg')}>Transparent SVG</button>
       <button type="button" disabled={busy} onClick={()=>void download(row,'zip')}>Evidence ZIP</button></div>)}
     {result.blocked.map(row=><p key={row.source_step+row.kind}>{row.kind}: {row.reason}</p>)}
     <p>{result.qualification}</p>
   </>}
   {error&&<p role="alert">{error}</p>}
 </section>;
}
