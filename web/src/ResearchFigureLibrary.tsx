import {useEffect,useState} from 'react';
import {searchScientificFigures,renderScientificSupplement,type ScientificFigureKind,type ScientificFigureLibrary,type ScientificFigureFormat} from './api';

type Source={id:string;tool:string};
interface Props {projectId:string;token:string;runId?:string;steps?:Source[];onRequest?:(kind:ScientificFigureKind)=>void}
const PAGE=40;
const err=(e:unknown)=>e instanceof Error?e.message:String(e);
export default function ResearchFigureLibrary({projectId,token,runId,steps=[],onRequest}:Props){
 const [open,setOpen]=useState(false),[draft,setDraft]=useState(''),[query,setQuery]=useState('');
 const [category,setCategory]=useState(''),[step,setStep]=useState(''),[offset,setOffset]=useState(0);
 const [catalog,setCatalog]=useState<ScientificFigureLibrary|null>(null),[error,setError]=useState('');
 const [selected,setSelected]=useState<ScientificFigureKind|null>(null),[image,setImage]=useState<Blob|null>(null);
 const [url,setUrl]=useState(''),[sourceHash,setSourceHash]=useState(''),[busy,setBusy]=useState(false);
 const tool=steps.find(s=>s.id===step)?.tool??'';
 const source=selected?steps.find(s=>s.id===step&&s.tool===selected.source_tool)??(!step?steps.find(s=>s.tool===selected.source_tool):undefined):undefined;
 useEffect(()=>{
   if(!open)return;
   let current=true;setError('');setCatalog(null);
   void searchScientificFigures(projectId,token,query,tool,category,offset,PAGE).then(v=>{if(current)setCatalog(v);}).catch(e=>{if(current)setError(err(e));});
   return()=>{current=false;};
 },[open,projectId,token,query,tool,category,offset]);
 useEffect(()=>{
   setImage(null);setSourceHash('');setSelected(null);setOffset(0);
 },[projectId,runId,step,category,query]);
 useEffect(()=>{
   if(!image){setUrl('');return;}
   const value=URL.createObjectURL(image);setUrl(value);return()=>URL.revokeObjectURL(value);
 },[image]);
 async function produce(format:ScientificFigureFormat,preview=false){
   if(!selected||!runId||!source)return;
   setBusy(true);setError('');
   try{
     const value=await renderScientificSupplement(projectId,token,runId,source.id,selected.kind,format);
     setSourceHash(value.sourceHash);
     if(preview)setImage(value.blob);
     else{
       const href=URL.createObjectURL(value.blob);const link=document.createElement('a');
       link.href=href;link.download=selected.kind+(format==='transparent_png'?'-transparent.png':format==='transparent_svg'?'-transparent.svg':'.'+format);document.body.appendChild(link);link.click();link.remove();
       window.setTimeout(()=>URL.revokeObjectURL(href),1000);
     }
   }catch(e){setError(err(e));}
   finally{setBusy(false);}
 }
 return <section aria-label="Scientific figure library" className="research-step">
   <button type="button" onClick={()=>setOpen(v=>!v)} aria-expanded={open}>{open?'Close figure library':'Open complete figure library'}</button>
   {open&&<>
     <form onSubmit={e=>{e.preventDefault();setOffset(0);setQuery(draft.trim());}}>
       <label>Find a scientific figure<input aria-label="Find a scientific figure" value={draft} onChange={e=>setDraft(e.target.value)}/></label>
       <button type="submit">Search figures</button>
     </form>
     <label>Category<select value={category} disabled={busy} onChange={e=>{setOffset(0);setCategory(e.target.value);}}>
       <option value="">All categories</option><option value="thematic_map">Thematic maps</option><option value="spatial_composite">Spatial composites</option><option value="scientific_statistic">Scientific statistics</option>
     </select></label>
     {runId&&<label>Source step<select value={step} disabled={busy} onChange={e=>{setOffset(0);setStep(e.target.value);}}>
       <option value="">All scientific tools</option>{steps.map(s=><option key={s.id} value={s.id}>{s.id} · {s.tool}</option>)}
     </select></label>}
     {catalog&&<>
       <p>{catalog.eligible} / {catalog.registered} eligible for professional selection · {catalog.matched} matching figures</p>
       <div style={{maxHeight:260,overflow:'auto'}}>{catalog.items.map(k=><button type="button" key={k.kind} disabled={busy}
         aria-pressed={selected?.kind===k.kind} onClick={()=>{setSelected(k);setImage(null);setSourceHash('');}}
         style={{display:'block',width:'100%',textAlign:'left'}}>{k.title} · {k.source_tool}</button>)}</div>
       <button type="button" disabled={offset===0||busy} onClick={()=>setOffset(v=>Math.max(0,v-PAGE))}>Previous figures</button>
       <button type="button" disabled={offset+PAGE>=catalog.matched||busy} onClick={()=>setOffset(v=>v+PAGE)}>Next figures</button>
     </>}
     {selected&&<div className="research-step"><strong>{selected.title}</strong><p>{selected.kind}</p>
       {selected.definition&&<p>{selected.definition}</p>}
       {onRequest&&<button type="button" disabled={busy} onClick={()=>onRequest(selected)}>Request this figure in research plan</button>}
       {runId&&<>{source?<><p>Verified source step: {source.id}</p>
          <button type="button" disabled={busy} onClick={()=>void produce('png',true)}>Generate scientific figure</button>
          <button type="button" disabled={busy} onClick={()=>void produce('transparent_png',true)}>Preview transparent figure</button>
          {([['png','Download PNG'],['svg','Download SVG'],['transparent_png','Download transparent PNG'],['transparent_svg','Download transparent SVG'],['zip','Download all four formats and evidence ZIP']] as const).map(([format,label])=><button type="button" key={format} disabled={busy} onClick={()=>void produce(format)}>{label}</button>)}
       </>:<p>This recipe requires a completed {selected.source_tool} source step. Run that scientific analysis first.</p>}</>}
       {url&&<img src={url} alt={selected.title} style={{display:'block',maxWidth:'100%',height:'auto'}}/>}
       {sourceHash&&<p>Source SHA-256: {sourceHash}</p>}
     </div>}
     {error&&<p role="alert">{error}</p>}
   </>}
 </section>;
}
