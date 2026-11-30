import {useEffect,useRef,useState} from 'react';
import {discoverTrustedSources,downloadTrustedSource,createFusionTarget,gridResearchCloud,type ResearchCloud,type RasterAsset,type TrustedSourceCollection,type TrustedSourceManifest} from './api';

type Props={projectId:string|null;token:string;disabled:boolean;onCreated:(a:RasterAsset)=>void;assets?:RasterAsset[];clouds?:ResearchCloud[];onCloudCreated?:(cloud:ResearchCloud)=>void};
export default function ResearchTrustedSources(p:Props){
 const [collection,setCollection]=useState<TrustedSourceCollection>('cop-dem-glo-30'),[bbox,setBbox]=useState('');
 const [start,setStart]=useState(''),[end,setEnd]=useState(''),[budget,setBudget]=useState('128');
 const [items,setItems]=useState<TrustedSourceManifest[]>([]),[selected,setSelected]=useState(''),[approved,setApproved]=useState(false);
 const [resolution,setResolution]=useState('10'),[cloud,setCloud]=useState(''),[template,setTemplate]=useState('');
 const [busy,setBusy]=useState(false),[error,setError]=useState(''),[message,setMessage]=useState('');
 const alive=useRef(true),lock=useRef(false);useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 const box=bbox.split(',').map(s=>s.trim()===''?NaN:Number(s));
 const valid=box.length===4&&box.every(Number.isFinite)&&box[0]>=-180&&box[2]<=180&&box[1]>-90&&box[3]<90&&box[2]>box[0]&&box[3]>box[1]&&box[2]-box[0]<=3&&box[3]-box[1]<=3;
 const choice=items.find(m=>m.manifest_sha256===selected),cap=Number(budget),blocked=busy||p.disabled||!p.projectId||!p.token;
 function reset(){setItems([]);setSelected('');setApproved(false);setMessage('');}
 async function run(fn:()=>Promise<void>){if(blocked||lock.current)return;lock.current=true;setBusy(true);setError('');try{await fn();}catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{lock.current=false;if(alive.current)setBusy(false);}}
 return <details><summary>Terrain, radar and LiDAR acquisition</summary><fieldset disabled={busy||p.disabled}>
  <label>Source collection<select value={collection} onChange={e=>{setCollection(e.target.value as TrustedSourceCollection);reset();}}><option value="cop-dem-glo-30">Copernicus GLO-30 surface elevation (DSM)</option><option value="sentinel-1-rtc">Sentinel-1 terrain-corrected radar</option><option value="3dep-lidar-copc">USGS 3DEP LiDAR (COPC)</option></select></label>
  <label>Source WGS84 bounds<input value={bbox} placeholder="-83.05,39.98,-83.02,40.01" onChange={e=>{setBbox(e.target.value);reset();}}/></label>
  {collection!=='cop-dem-glo-30'&&<><label>Source start date<input type="date" value={start} onChange={e=>{setStart(e.target.value);reset();}}/></label><label>Source end date<input type="date" value={end} onChange={e=>{setEnd(e.target.value);reset();}}/></label></>}
  <label>Analysis grid resolution (metres)<input type="number" min="2" max="1000" value={resolution} onChange={e=>setResolution(e.target.value)}/></label>
  <button type="button" disabled={blocked||!valid||!Number.isFinite(Number(resolution))||Number(resolution)<2||Number(resolution)>1000} onClick={()=>void run(async()=>{const r=await createFusionTarget(p.projectId!,p.token,box,Number(resolution));if(alive.current){p.onCreated(r.asset);setMessage('Created metric target grid. Select it as the cube target.');}})}>Create metric analysis grid</button>
  <button type="button" disabled={blocked||!valid||(collection!=='cop-dem-glo-30'&&(!start||!end||start>end))} onClick={()=>void run(async()=>{
   reset();const result=await discoverTrustedSources(p.projectId!,p.token,{collection,bbox:box,...(collection==='cop-dem-glo-30'?{}:{start:start+'T00:00:00Z',end:end+'T23:59:59Z'})});
   if(alive.current){setItems(result.candidates);setMessage(result.candidates.length?'Select a catalog asset to acquire.':'No qualifying asset on this catalog page.');}
  })}>Find terrain, radar or LiDAR data</button>
  {items.length>0&&<label>Available source asset<select value={selected} onChange={e=>{setSelected(e.target.value);setApproved(false);}}><option value="">Choose an asset</option>{items.map(m=><option key={m.manifest_sha256} value={m.manifest_sha256}>{m.item} · {m.role}</option>)}</select></label>}
  {choice&&<section aria-label="Trusted source receipt"><p>{choice.quantity} · {choice.unit}{choice.vertical_datum?' · '+choice.vertical_datum:''}</p><p>{choice.start_datetime} – {choice.end_datetime}</p>
   <p>{collection==='cop-dem-glo-30'?'Surface elevation includes vegetation and buildings. The catalog date is not a survey epoch.':choice.qualification}</p>
   <label>Maximum download MiB<input type="number" min="16" max={collection==='3dep-lidar-copc'?128:2048} value={budget} onChange={e=>{setBudget(e.target.value);setApproved(false);}}/></label>
   <label className="gis-check"><input type="checkbox" checked={approved} onChange={e=>setApproved(e.target.checked)}/> Acquire this source within the selected byte budget</label>
   <button type="button" disabled={blocked||!approved||!Number.isInteger(cap)||cap<16||cap>(collection==='3dep-lidar-copc'?128:2048)} onClick={()=>void run(async()=>{
    setApproved(false);const result=await downloadTrustedSource(p.projectId!,p.token,choice,cap);
    if(alive.current){if(result.asset_kind==='raster')p.onCreated(result.asset as RasterAsset);else p.onCloudCreated?.(result.asset as ResearchCloud);setMessage('Acquired '+result.asset.name+(result.asset_kind==='cloud'?'. Available in project LiDAR inputs.':'. Select and qualify this raster in research inputs.'));}
   })}>Acquire selected source</button></section>}
  {(p.clouds??[]).length>0&&<fieldset><legend>Observed LiDAR surfaces</legend>
   <label>Surface grid point cloud<select value={cloud} onChange={e=>setCloud(e.target.value)}><option value="">Choose classified cloud</option>{(p.clouds??[]).map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
   <label>LiDAR native target grid<select value={template} onChange={e=>setTemplate(e.target.value)}><option value="">Choose grid in cloud horizontal CRS</option>{(p.assets??[]).map(a=><option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
   <button type="button" disabled={blocked||!cloud||!template} onClick={()=>void run(async()=>{const c=p.clouds?.find(x=>x.id===cloud),a=p.assets?.find(x=>x.id===template);if(!c||!a?.sha256)return;const r=await gridResearchCloud(p.projectId!,p.token,c,a);if(alive.current){p.onCreated(r.asset);setMessage('Created observed ground (band 1), surface maximum (band 2) and return counts (bands 3–4). Supply uncertainty separately.');}})}>Grid classified LiDAR returns</button>
  </fieldset>}
  {busy&&<p role="status">Acquiring catalog data…</p>}{message&&<p role="status">{message}</p>}{error&&<p role="alert">{error}</p>}
 </fieldset></details>;
}
