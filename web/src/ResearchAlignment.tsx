import {useEffect,useRef,useState} from 'react';
import {alignResearchRaster,type RasterAsset,type ResearchAlignmentResult} from './api';

interface Props {
 projectId:string|null;token:string;assets:RasterAsset[];disabled:boolean;onCreated:(asset:RasterAsset)=>void;
}

export default function ResearchAlignment(p:Props){
 const [source,setSource]=useState(''),[template,setTemplate]=useState('');
 const [kind,setKind]=useState<'continuous'|'categorical'>('continuous');
 const [method,setMethod]=useState<'nearest'|'bilinear'>('bilinear');
 const [minimum,setMinimum]=useState('0.95'),[confirmed,setConfirmed]=useState(false);
 const [pending,setPending]=useState(false),[error,setError]=useState('');
 const [result,setResult]=useState<ResearchAlignmentResult|null>(null);
 const alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 const assets=p.assets.filter(a=>/^[0-9a-f]{64}$/.test(a.sha256??''));
 const s=assets.find(a=>a.id===source&&a.bands===1),t=assets.find(a=>a.id===template);
 const fraction=Number(minimum);
 function changed(){setConfirmed(false);setResult(null);setError('');}
 async function execute(){
   if(!p.projectId||!p.token||!s?.sha256||!t?.sha256||!confirmed||pending||p.disabled||!(fraction>0&&fraction<=1))return;
   setPending(true);setError('');setResult(null);setConfirmed(false);
   try{
     const response=await alignResearchRaster(p.projectId,p.token,{source_id:s.id,template_id:t.id,
       source_sha256:s.sha256,template_sha256:t.sha256,kind,method,minimum_valid_fraction:fraction,confirm_derived_grid:true});
     if(alive.current){p.onCreated(response.asset);setResult(response);}
   }catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}
   finally{if(alive.current)setPending(false);}
 }
 return <fieldset><legend>Explicit raster alignment</legend>
   <p>Create a derived single-band raster on an existing projected grid. The original inputs are unchanged; this does not approve the output for research.</p>
   <label>Alignment source<select aria-label="Alignment source" disabled={pending} value={source} onChange={e=>{setSource(e.target.value);changed();}}>
     <option value="">Choose single-band raster</option>{assets.filter(a=>a.bands===1).map(a=><option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
   <label>Alignment template<select aria-label="Alignment template" disabled={pending} value={template} onChange={e=>{setTemplate(e.target.value);changed();}}>
     <option value="">Choose target grid</option>{assets.map(a=><option key={a.id} value={a.id}>{a.name} · {a.width} × {a.height}</option>)}</select></label>
   <label>Raster semantics<select aria-label="Raster semantics" disabled={pending} value={kind} onChange={e=>{const next=e.target.value as typeof kind;setKind(next);if(next==='categorical')setMethod('nearest');changed();}}>
     <option value="continuous">Continuous physical values</option><option value="categorical">Categorical class codes</option></select></label>
   <label>Resampling<select aria-label="Resampling" disabled={pending} value={method} onChange={e=>{setMethod(e.target.value as typeof method);changed();}}>
     <option value="nearest">Nearest neighbor</option>{kind==='continuous'&&<option value="bilinear">Strict bilinear</option>}</select></label>
   <label>Minimum valid template fraction<input type="number" min="0.01" max="1" step="0.01" disabled={pending} value={minimum} onChange={e=>{setMinimum(e.target.value);changed();}}/></label>
   <label className="gis-check"><input type="checkbox" checked={confirmed} disabled={pending} onChange={e=>setConfirmed(e.target.checked)}/> Approve this derived grid and resampling method</label>
   <button type="button" disabled={p.disabled||pending||!p.projectId||!p.token||!s||!t||!confirmed||!(fraction>0&&fraction<=1)} onClick={()=>void execute()}>{pending?'Aligning raster…':'Create aligned raster'}</button>
   {error&&<p role="alert">{error}</p>}
   {result&&<section aria-label="Alignment receipt"><strong>Derived raster created</strong>
     <p>{result.asset.name} · {result.alignment.shape[1]} × {result.alignment.shape[0]} · {(100*result.alignment.valid_fraction).toFixed(2)}% valid</p>
     <p>{result.alignment.qualification}</p><p>Select the new asset explicitly and recheck workflow readiness.</p></section>}
 </fieldset>;
}
