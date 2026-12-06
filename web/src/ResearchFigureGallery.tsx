
import {useEffect,useState} from 'react';
import {getResearchPublication,researchFigureBlob,renderScientificSupplement,type ScientificFigureFormat,type ResearchPublication} from './api';

export default function ResearchFigureGallery({projectId,token,runId}:{projectId:string;token:string;runId:string}){
 const [publication,setPublication]=useState<ResearchPublication|null>(null);
 const [selected,setSelected]=useState('');
 const [image,setImage]=useState('');
 const [error,setError]=useState('');
 const [busy,setBusy]=useState(false);
 useEffect(()=>{
   let disposed=false,timer:number|undefined;
   const refresh=()=>getResearchPublication(projectId,token,runId).then(value=>{
     if(disposed)return;setPublication(value);setError('');
     if(value.status==='pending')timer=window.setTimeout(refresh,1500);
   }).catch(e=>{if(!disposed)setError(e instanceof Error?e.message:String(e));});
   void refresh();return()=>{disposed=true;window.clearTimeout(timer);};
 },[projectId,token,runId]);
 const figures=publication?.figures??[];
 const figure=figures.find(f=>f.png===selected)??figures.find(f=>f.status==='rendered');
 useEffect(()=>{
   let disposed=false,url='';
   setImage('');
   if(figure?.png)void researchFigureBlob(projectId,token,runId,figure.png).then(blob=>{
      if(disposed)return;url=URL.createObjectURL(blob);setImage(url);
   }).catch(e=>{if(!disposed)setError(e instanceof Error?e.message:String(e));});
   return()=>{disposed=true;if(url)URL.revokeObjectURL(url);};
 },[projectId,token,runId,figure?.png]);
 async function download(format:ScientificFigureFormat){
   if(!figure||figure.status!=='rendered')return;
   setBusy(true);setError('');
   try{
     const blob=format==='png'||format==='svg'
       ?await researchFigureBlob(projectId,token,runId,format==='png'?figure.png!:figure.svg!)
       :(await renderScientificSupplement(projectId,token,runId,figure.source_step,figure.kind,format)).blob;
     const suffix=format==='transparent_png'?'-transparent.png':format==='transparent_svg'?'-transparent.svg':'.'+format;
     const href=URL.createObjectURL(blob);const link=document.createElement('a');
     link.href=href;link.download=figure.kind+suffix;document.body.appendChild(link);link.click();link.remove();
     window.setTimeout(()=>URL.revokeObjectURL(href),1000);
   }catch(e){setError(e instanceof Error?e.message:String(e));}finally{setBusy(false);}
 }
 async function retry(){
   setBusy(true);setError('');
   try{setPublication(await getResearchPublication(projectId,token,runId,true));}
   catch(e){setError(e instanceof Error?e.message:String(e));}
   finally{setBusy(false);}
 }
 return <section aria-label="Scientific figures" className="research-step">
   <strong>Scientific figures</strong>
   <p role="status">Publication: {publication?.status??'pending'}</p>
   {publication?.status==='failed'&&<><p>Figure publication failed: {publication.error}</p><button type="button" disabled={busy} onClick={()=>void retry()}>Retry scientific publication</button></>}
   {error&&<p role="alert">{error}</p>}
   {figure&&<><label>Figure<select aria-label="Scientific figure" value={figure.png??''} onChange={e=>setSelected(e.target.value)}>{figures.filter(f=>f.status==='rendered').map(f=><option key={f.png} value={f.png}>{f.title} · {f.source_step}</option>)}</select></label>
   {image&&<img alt={figure.title} src={image} style={{display:'block',maxWidth:'100%',height:'auto'}}/>}
   <p>{figure.caption}</p>
   <div className="research-actions">
     {([['png','PNG'],['svg','SVG'],['transparent_png','Transparent PNG'],['transparent_svg','Transparent SVG'],['zip','All formats and evidence ZIP']] as const).map(([format,label])=><button type="button" key={format} disabled={busy} onClick={()=>void download(format)}>{label}</button>)}
   </div></>}
   {figures.filter(f=>f.status==='not_applicable').map(f=><p key={f.kind+':'+f.source_step}>{f.title}: {f.reason}</p>)}
 </section>;
}
