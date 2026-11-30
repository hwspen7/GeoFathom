import {useEffect,useRef,useState} from 'react';
import {discoverResearchScenes,resolveResearchAcquisition,downloadResearchAcquisition,assembleResearchOptical,
 type RasterAsset,type ResearchAcquisitionRole,type ResearchAcquisitionManifest,type ResearchSceneCandidate,
 type ResearchOpticalRole,type ResearchAssemblyBand,type ResearchAssemblyResult} from './api';

const roles:ResearchOpticalRole[]=['red','nir','blue','green','swir1','swir2','rededge'];
type Choice={id:string;band:string;encoding:'metadata'|'explicit';scale:string;offset:string};
const empty=():Choice=>({id:'',band:'1',encoding:'metadata',scale:'1',offset:'0'});
type Props={projectId:string|null;token:string;assets:RasterAsset[];disabled:boolean;onCreated:(asset:RasterAsset)=>void};
const bounds=(s:string)=>s.split(',').map(v=>v.trim()===''?NaN:Number(v));
const validBounds=(v:number[])=>v.length===4&&v.every(Number.isFinite)&&v[0]>=-180&&v[2]<=180&&v[1]>-90&&v[3]<90&&v[2]>v[0]&&v[3]>v[1]&&v[2]-v[0]<=3&&v[3]-v[1]<=3;
const errorText=(e:unknown)=>e instanceof Error?e.message:String(e);

export default function ResearchDataAcquisition(p:Props){
 const [bbox,setBbox]=useState(''),[start,setStart]=useState(''),[end,setEnd]=useState('');
 const [scenes,setScenes]=useState<ResearchSceneCandidate[]|null>(null),[item,setItem]=useState(''),[role,setRole]=useState<ResearchAcquisitionRole>('red');
 const [manifest,setManifest]=useState<ResearchAcquisitionManifest|null>(null),[confirm,setConfirm]=useState(false);
 const [template,setTemplate]=useState(''),[date,setDate]=useState(''),[choices,setChoices]=useState<Partial<Record<ResearchOpticalRole,Choice>>>({});
 const [quality,setQuality]=useState<Choice>(empty),[scheme,setScheme]=useState<'binary'|'sentinel_clear'>('sentinel_clear');
 const [minimum,setMinimum]=useState('0.5'),[attested,setAttested]=useState(false),[result,setResult]=useState<ResearchAssemblyResult|null>(null);
 const [busy,setBusy]=useState(false),[error,setError]=useState(''),[downloaded,setDownloaded]=useState('');
 const alive=useRef(true),lock=useRef(false);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 const assets=p.assets.filter(a=>/^[0-9a-f]{64}$/.test(a.sha256??''));
 const grid=assets.find(a=>a.id===template),box=bounds(bbox),fraction=Number(minimum);
 const blocked=busy||p.disabled||!p.projectId||!p.token;
 function source(c:Choice):ResearchAssemblyBand|null{
  const a=assets.find(v=>v.id===c.id),band=Number(c.band),scale=Number(c.scale),offset=Number(c.offset);
  return a?.sha256&&Number.isInteger(band)&&band>=1&&band<=a.bands&&band<=1024&&Number.isFinite(scale)&&scale>0&&scale<=1e6&&Number.isFinite(offset)&&Math.abs(offset)<=1e6?
    {image_id:a.id,sha256:a.sha256,band,encoding:c.encoding,scale,offset}:null;
 }
 const entries=roles.filter(r=>choices[r]?.id).map(r=>[r,source(choices[r]!)] as const),qa=source(quality);
 const distinct=new Set([...entries.map(([,v])=>v),qa].filter(Boolean).map(v=>v!.image_id+':'+v!.band)).size===entries.length+1;
 function invalidateAssembly(){setAttested(false);setResult(null);}
 function invalidateManifest(){setManifest(null);setConfirm(false);setDownloaded('');}
 async function perform(fn:()=>Promise<void>){
  if(blocked||lock.current)return;lock.current=true;setBusy(true);setError('');
  try{await fn();}catch(e){if(alive.current)setError(errorText(e));}
  finally{lock.current=false;if(alive.current)setBusy(false);}
 }
 function choiceRow(label:string,c:Choice,update:(next:Choice)=>void,calibration:boolean){
  function change(next:Choice){update(next);invalidateAssembly();}
  return <div key={label}><label>{label} asset<select value={c.id} disabled={busy} onChange={e=>change({...empty(),id:e.target.value})}>
   <option value="">None</option>{assets.map(a=><option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
   {c.id&&<><label>{label} band<input type="number" min="1" max={assets.find(a=>a.id===c.id)?.bands??1} value={c.band} disabled={busy} onChange={e=>change({...c,band:e.target.value})}/></label>
   {calibration&&<><label>{label} calibration<select value={c.encoding} disabled={busy} onChange={e=>change({...c,encoding:e.target.value as Choice['encoding']})}><option value="metadata">GeoTIFF metadata</option><option value="explicit">Explicit scale and offset</option></select></label>
    {c.encoding==='explicit'&&<><label>{label} scale<input type="number" step="any" value={c.scale} disabled={busy} onChange={e=>change({...c,scale:e.target.value})}/></label><label>{label} offset<input type="number" step="any" value={c.offset} disabled={busy} onChange={e=>change({...c,offset:e.target.value})}/></label></>}</>}</>}
  </div>;
 }
 return <details><summary>Public imagery acquisition and multisource assembly</summary>
 <fieldset disabled={busy}><legend>Study envelope</legend>
  <label>WGS84 bounds (west, south, east, north)<input value={bbox} placeholder="-83.05, 39.98, -83.02, 40.01" onChange={e=>{setBbox(e.target.value);setScenes(null);invalidateAssembly();}}/></label>
  <p>Maximum three degrees per dimension. Assembly is limited to one million target cells and uses the bounding envelope, not a polygon clip.</p>
 </fieldset>
 <fieldset disabled={busy}><legend>Sentinel-2 L2A acquisition</legend>
  <label>Acquisition start<input type="date" value={start} onChange={e=>{setStart(e.target.value);setScenes(null);}}/></label>
  <label>Acquisition end<input type="date" value={end} onChange={e=>{setEnd(e.target.value);setScenes(null);}}/></label>
  <button type="button" disabled={blocked||!validBounds(box)||!start||!end||start>end} onClick={()=>void perform(async()=>{const r=await discoverResearchScenes(p.projectId!,p.token,{bbox:box,start_date:start,end_date:end});if(alive.current)setScenes(r.candidates);})}>Discover public scenes</button>
  {scenes&&<label>Discovered candidate<select value={scenes.some(s=>s.id===item)?item:''} onChange={e=>{setItem(e.target.value);invalidateManifest();}}>
   <option value="">{scenes.length?'Choose candidate':'No qualifying scene on this page'}</option>{scenes.map(s=><option key={s.id} value={s.id}>{s.id} · {s.reported_cloud_percent}% scene cloud</option>)}</select></label>}
  <label>Sentinel item ID<input value={item} onChange={e=>{setItem(e.target.value);invalidateManifest();}}/></label>
  <label>Acquisition band<select value={role} onChange={e=>{setRole(e.target.value as ResearchAcquisitionRole);invalidateManifest();}}>{[...roles,'scl'].map(r=><option key={r} value={r}>{r.toUpperCase()}</option>)}</select></label>
  <button type="button" disabled={blocked||!item.trim()} onClick={()=>void perform(async()=>{invalidateManifest();const r=await resolveResearchAcquisition(p.projectId!,p.token,item.trim(),role);if(alive.current)setManifest(r);})}>Resolve public asset</button>
  {manifest&&<section aria-label="Public acquisition manifest"><p>{manifest.item} · {manifest.role} · {manifest.acquired_at}</p><p style={{overflowWrap:'anywhere'}}>{manifest.href}</p>
   <p>{manifest.catalog_calibration?'Catalog scale '+manifest.catalog_calibration.scale+'; offset '+manifest.catalog_calibration.offset:'No complete catalog calibration.'}</p>
   <p>{manifest.qualification} Maximum 256 MiB per downloaded file.</p>
   <label className="gis-check"><input type="checkbox" checked={confirm} onChange={e=>setConfirm(e.target.checked)}/> Approve this raw public asset download</label>
   <button type="button" disabled={blocked||!confirm} onClick={()=>void perform(async()=>{setConfirm(false);const r=await downloadResearchAcquisition(p.projectId!,p.token,manifest);if(alive.current){p.onCreated(r.asset);setDownloaded(r.asset.name);}})}>Download approved asset</button></section>}
  {downloaded&&<p role="status">Raw asset created: {downloaded}. Research approval is separate.</p>}
 </fieldset>
 <fieldset disabled={busy}><legend>Multiresolution optical assembly</legend>
  <p>Explicit nearest target-center sampling; preserves physical calibration and applies a common binary QA mask. No added native resolution.</p>
  <label>Assembly template<select value={template} onChange={e=>{setTemplate(e.target.value);invalidateAssembly();}}><option value="">Choose projected raster</option>{assets.map(a=><option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
  {roles.map(r=>choiceRow('Assembly '+r.toUpperCase(),choices[r]??empty(),v=>setChoices(old=>({...old,[r]:v})),true))}
  {choiceRow('Assembly QA',quality,setQuality,false)}
  <label>Assembly QA scheme<select value={scheme} onChange={e=>{setScheme(e.target.value as typeof scheme);invalidateAssembly();}}><option value="sentinel_clear">Sentinel SCL</option><option value="binary">Binary mask</option></select></label>
  <label>Assembly acquisition date<input type="date" value={date} onChange={e=>{setDate(e.target.value);invalidateAssembly();}}/></label>
  <label>Assembly minimum common fraction<input type="number" min=".01" max="1" step=".01" value={minimum} onChange={e=>{setMinimum(e.target.value);invalidateAssembly();}}/></label>
  <label className="gis-check"><input type="checkbox" checked={attested} onChange={e=>setAttested(e.target.checked)}/> Confirm same acquisition, roles, calibration and derived grid</label>
  <button type="button" disabled={blocked||!grid?.sha256||!validBounds(box)||entries.length<2||!entries.every(([,v])=>v)||!qa||!distinct||!date||!attested||!(fraction>0&&fraction<=1)} onClick={()=>void perform(async()=>{
   if(!grid?.sha256||!qa)return;setAttested(false);
   const r=await assembleResearchOptical(p.projectId!,p.token,{template_id:grid.id,template_sha256:grid.sha256,bbox:box,bindings:Object.fromEntries(entries) as Partial<Record<ResearchOpticalRole,ResearchAssemblyBand>>,
    qa:{image_id:qa.image_id,sha256:qa.sha256,band:qa.band,scheme},acquisition_date:date,minimum_valid_fraction:fraction,confirm_same_acquisition_and_calibration:true});
   if(alive.current){p.onCreated(r.asset);setResult(r);}
  })}>Create multisource optical asset</button>
  {result&&<section aria-label="Multisource assembly receipt"><strong>Created unapproved optical asset</strong><p>{result.asset.name} · {(100*result.assembly.common_valid_fraction).toFixed(2)}% common valid</p>
   <p>{Object.entries(result.assembly.band_roles).map(([r,i])=>r.toUpperCase()+': '+i).join(' · ')} · QA: {result.assembly.qa_band} (binary)</p><p>{result.assembly.qualification}</p><p>Explicitly select the asset and confirm its role mapping in research inputs.</p></section>}
 </fieldset>{busy&&<p role="status">Processing approved operation…</p>}{error&&<p role="alert">{error}</p>}
 </details>;
}
