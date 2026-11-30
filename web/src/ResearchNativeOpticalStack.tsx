import {useEffect,useRef,useState} from 'react';
import {buildResearchOpticalStack,type RasterAsset,type ResearchOpticalRole,type ResearchOpticalStackBand,type ResearchOpticalStackResult} from './api';

const roles:ResearchOpticalRole[]=['red','nir','blue','green','swir1','swir2','rededge'];
type Choice={id:string;band:string};
const empty=():Choice=>({id:'',band:'1'});
export default function ResearchNativeOpticalStack(p:{projectId:string|null;token:string;assets:RasterAsset[];disabled:boolean;onCreated:(asset:RasterAsset)=>void}){
 const [choices,setChoices]=useState<Partial<Record<ResearchOpticalRole,Choice>>>({});
 const [qa,setQa]=useState<Choice>(empty),[scheme,setScheme]=useState<'binary'|'sentinel_clear'|'landsat_clear'>('sentinel_clear');
 const [date,setDate]=useState(''),[minimum,setMinimum]=useState('0.95'),[reflectance,setReflectance]=useState(false),[same,setSame]=useState(false);
 const [busy,setBusy]=useState(false),[error,setError]=useState(''),[result,setResult]=useState<ResearchOpticalStackResult|null>(null);
 const alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 const assets=p.assets.filter(a=>/^[0-9a-f]{64}$/.test(a.sha256??''));
 const resolve=(c:Choice):ResearchOpticalStackBand|null=>{
  const a=assets.find(x=>x.id===c.id);const band=Number(c.band);
  return a?.sha256&&Number.isInteger(band)&&band>=1&&band<=Math.min(a.bands,64)?{image_id:a.id,sha256:a.sha256,band}:null;
 };
 const selected=roles.filter(r=>choices[r]?.id);
 const entries=selected.map(r=>[r,resolve(choices[r]!)] as const);
 const quality=resolve(qa),fraction=Number(minimum);
 const distinct=new Set([...entries.map(([,b])=>b),quality].filter(Boolean).map(b=>b!.image_id+':'+b!.band)).size===selected.length+1;
 const ready=Boolean(p.projectId&&p.token&&!p.disabled&&!busy&&selected.length>=2&&entries.every(([,b])=>b)&&quality&&distinct&&date&&fraction>0&&fraction<=1&&reflectance&&same);
 function reset(){setResult(null);setError('');setReflectance(false);setSame(false);}
 function row(label:string,c:Choice,change:(v:Choice)=>void){
  return <div key={label}><label>{label} source<select aria-label={label+' source'} value={c.id} disabled={busy} onChange={e=>{change({id:e.target.value,band:'1'});reset();}}>
    <option value="">Not selected</option>{assets.map(a=><option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
    {c.id&&<label>{label} band<input type="number" min="1" max={Math.min(64,assets.find(a=>a.id===c.id)?.bands??1)} value={c.band} disabled={busy} onChange={e=>{change({...c,band:e.target.value});reset();}}/></label>}</div>;
 }
 async function execute(){
  if(!ready||!quality||!p.projectId)return;
  setBusy(true);setResult(null);setError('');
  try{
   const response=await buildResearchOpticalStack(p.projectId,p.token,{bands:Object.fromEntries(entries) as Partial<Record<ResearchOpticalRole,ResearchOpticalStackBand>>,quality,quality_scheme:scheme,acquisition_date:date,minimum_valid_fraction:fraction,confirm_reflectance:reflectance,confirm_same_acquisition:same});
   if(alive.current){p.onCreated(response.asset);setResult(response);setReflectance(false);setSame(false);}
  }catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}
  finally{if(alive.current)setBusy(false);}
 }
 return <details><summary>Native optical stack</summary><fieldset><legend>Native optical band assembly</legend>
  <p>Combine 2–7 reflectance bands on exactly identical native grids. A same or integer-nested coarser QA grid is permitted; spectral resampling is not.</p>
  {roles.map(r=>row(r.toUpperCase(),choices[r]??empty(),v=>setChoices(old=>({...old,[r]:v}))))}
  {row('Quality',qa,setQa)}
  <label>Stack quality scheme<select value={scheme} disabled={busy} onChange={e=>{setScheme(e.target.value as typeof scheme);reset();}}><option value="sentinel_clear">Sentinel SCL</option><option value="landsat_clear">Landsat QA_PIXEL</option><option value="binary">Binary clear mask</option></select></label>
  <label>Stack acquisition date<input type="date" value={date} disabled={busy} onChange={e=>{setDate(e.target.value);reset();}}/></label>
  <label>Minimum common clear fraction<input type="number" min=".01" max="1" step=".01" value={minimum} disabled={busy} onChange={e=>{setMinimum(e.target.value);reset();}}/></label>
  <label className="gis-check"><input type="checkbox" checked={reflectance} disabled={busy} onChange={e=>setReflectance(e.target.checked)}/> Confirm source calibration and band roles</label>
  <label className="gis-check"><input type="checkbox" checked={same} disabled={busy} onChange={e=>setSame(e.target.checked)}/> Confirm same acquisition and quality semantics</label>
  <button type="button" disabled={!ready} onClick={()=>void execute()}>{busy?'Assembling native stack…':'Create native optical stack'}</button>
  {error&&<p role="alert">{error}</p>}
  {result&&<section aria-label="Native optical stack receipt"><strong>Created unapproved optical asset</strong><p>{result.asset.name} · {(100*result.stack.valid_fraction).toFixed(2)}% common clear valid</p>
   <p>{Object.entries(result.stack.band_roles).map(([r,b])=>r.toUpperCase()+': '+b).join(' · ')} · QA: {result.stack.qa_band} ({result.stack.quality.scheme})</p>
   <p>{result.stack.qualification}</p><p>Select the new image and confirm its band mappings in Optical ecology inputs before planning.</p></section>}
 </fieldset></details>;
}
