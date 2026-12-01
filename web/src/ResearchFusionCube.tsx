import {useEffect,useRef,useState} from 'react';
import {queueFusionCube,getGISJob,cancelGISJob,downloadRemoteDiskJob,registerRemoteJobImagery,type GISJob,type RasterAsset,type FusionCalibration,listFusionCalibrations} from './api';

type Props={projectId:string|null;token:string;assets:RasterAsset[];disabled:boolean;onCreated:(a:RasterAsset)=>void};
type Product='ndvi'|'radar_db_ratio'|'canopy_height';
type Choice={asset:string;band:string;sd:string;scale:string;offset:string;qa:string;time:string;sdBand:string;model:string;shared:Record<string,string>;group:string;loading:string};
type Epoch={date:string;channels:Record<string,Choice>};
const definitions:Record<Product,{roles:string[];unit:string;quantity:string[];label:string}>={
 ndvi:{roles:['red','nir'],quantity:['reflectance','reflectance'],unit:'reflectance',label:'Vegetation index (NDVI)'},
 radar_db_ratio:{roles:['vv','vh'],quantity:['gamma0','gamma0'],unit:'linear_power',label:'Radar VH/VV ratio (dB)'},
 canopy_height:{roles:['dtm','dsm'],quantity:['dtm','dsm'],unit:'m',label:'Surface minus ground height'},
};
const empty=():Choice=>({asset:'',band:'1',sd:'',scale:'1',offset:'0',qa:'',time:'',sdBand:'',model:'',shared:{},group:'',loading:''});
const epoch=():Epoch=>({date:'',channels:{}});
export default function ResearchFusionCube(p:Props){
 const [products,setProducts]=useState<Product[]>(['ndvi']),[epochs,setEpochs]=useState<Epoch[]>([epoch(),epoch(),epoch()]);
 const [target,setTarget]=useState(''),[sensor,setSensor]=useState(''),[datum,setDatum]=useState(''),[orbit,setOrbit]=useState(''),[pass,setPass]=useState('ascending');
 const [pairHours,setPairHours]=useState('24');
 const [pairRho,setPairRho]=useState('0'),[timeRho,setTimeRho]=useState('0'),[evidence,setEvidence]=useState(''),[attested,setAttested]=useState(false);
 const [busy,setBusy]=useState(false),[error,setError]=useState(''),[job,setJob]=useState<GISJob|null>(null),[workers,setWorkers]=useState('1');
 const [models,setModels]=useState<FusionCalibration[]>([]);
 const alive=useRef(true),lock=useRef(false);useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 const assets=p.assets.filter(a=>/^[0-9a-f]{64}$/.test(a.sha256??''));
 const running=job&&['queued','running'].includes(job.status),blocked=busy||Boolean(running)||p.disabled||!p.projectId||!p.token;
 useEffect(()=>{
  if(!p.projectId||!job||!['queued','running'].includes(job.status))return;
  let stopped=false;
  const timer=setInterval(()=>{void getGISJob(p.projectId!,job.id).then(j=>{if(!stopped)setJob(j);}).catch(e=>{if(!stopped)setError(String(e));});},1000);
  return()=>{stopped=true;clearInterval(timer);};
 },[p.projectId,job?.id,job?.status]);
 function change(fn:()=>void){fn();setAttested(false);setError('');}
 function selectedAsset(id:string,role:string):Choice{
  const a=assets.find(v=>v.id===id);let meta:Record<string,unknown>={};
  try{const parsed=JSON.parse(a?.provenance??'');if(parsed&&typeof parsed==='object'&&!Array.isArray(parsed))meta=parsed;}catch{/* Uploaded rasters can have plain text provenance. */}
  const calibration=meta.catalog_calibration as {scale?:number;offset?:number}|undefined;
  const mapping=meta.band_roles as Record<string,number>|undefined;
  const calibrated=meta.schema==='geofathom-fusion-calibration-1';
  const groups=calibrated&&Array.isArray(meta.shared_error_groups)?meta.shared_error_groups.filter((g):g is string=>typeof g==='string'):[];
  const regional=meta.schema==='geofathom-regional-asset-1'?meta.source_product as Record<string,unknown>:null;
  if(regional){meta={...meta,...regional};}
  const roles=regional?.band_roles as Record<string,number>|undefined;
  return {...empty(),sdBand:calibrated?'2':'',shared:Object.fromEntries(groups.map((g,i)=>[g,'@'+(i+3)])),asset:id,band:String(roles?.[role]??mapping?.[role]??1),qa:typeof meta.qa_band==='number'?String(meta.qa_band):'',
   scale:String(calibration?.scale??1),offset:String(calibration?.offset??0),
   time:typeof meta.acquired_at==='string'?meta.acquired_at:typeof meta.datetime==='string'?meta.datetime:''};
 }
 function update(i:number,name:string,value:Choice){change(()=>setEpochs(old=>old.map((e,j)=>j===i?{...e,channels:{...e.channels,[name]:value}}:e)));}
 const roles=products.flatMap(k=>definitions[k].roles);
 const reference=(id:string,band:number)=>{const a=assets.find(x=>x.id===id);if(!a?.sha256||!Number.isInteger(band)||band<1||band>a.bands)throw Error('Select valid source assets and bands.');return {image_id:a.id,sha256:a.sha256,band};};
 async function perform(fn:()=>Promise<void>){if(lock.current)return;lock.current=true;setBusy(true);setError('');try{await fn();}catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{lock.current=false;if(alive.current)setBusy(false);}}
 async function submit(){
  if(blocked||!attested)return;
  await perform(async()=>{
   if(!products.length||evidence.trim().length<20||!sensor.trim())throw Error('Choose products and document calibration and error evidence.');
   const rho=Number(timeRho),pair=Number(pairRho);
   if(!Number.isFinite(rho)||rho<=-1/(epochs.length-1)||rho>=1||!Number.isFinite(pair)||Math.abs(pair)>=1)throw Error('Error correlation must define nonsingular covariance.');
   const dateValues=epochs.map(e=>Date.parse(e.date+'T00:00:00Z'));
   if(dateValues.some((d,i)=>!Number.isFinite(d)||(i>0&&d<=dateValues[i-1])))throw Error('Use at least three unique increasing observation dates.');
   const payload={target:reference(target,1),products,pair_correlation:Object.fromEntries(products.map(k=>[k,pair])),
    temporal_correlation:epochs.map((_,i)=>epochs.map((__,j)=>i===j?1:rho)),temporal_error_evidence:evidence,
    max_time_offset_hours:Number(pairHours),tile:64,workers:Number(workers),memory_mb:512,disk_budget_mb:4096,
    epochs:epochs.map((e,i)=>({id:'epoch-'+(i+1),datetime:e.date+'T00:00:00Z',channels:Object.fromEntries(products.flatMap(product=>{
     const d=definitions[product];return d.roles.map((role,j)=>{
      const c=e.channels[role]??empty(),sd=Number(c.sd),scale=Number(c.scale),offset=Number(c.offset);
      if((!c.sdBand&&(!c.sd||!(sd>0)||!Number.isFinite(sd)))||!(scale>0)||!Number.isFinite(scale)||!Number.isFinite(offset))throw Error('Every channel requires finite calibration and positive physical standard uncertainty.');
      const source=reference(c.asset,Number(c.band));const height=product==='canopy_height';
      if(height&&!datum.trim())throw Error('Declare the common vertical datum for height subtraction.');
      const timing=height?{valid_from:epochs[0].date+'T00:00:00Z',valid_until:epochs.at(-1)!.date+'T23:59:59Z'}:{datetime:c.time||e.date+'T00:00:00Z'};
      const shared:Record<string,unknown>=Object.fromEntries(Object.entries(c.shared).map(([g,v])=>[g,v.startsWith('@')?reference(c.asset,Number(v.slice(1))):Number(v)]));
      if(c.group){if(!c.loading||!Number.isFinite(Number(c.loading)))throw Error('Supply a finite signed systematic loading.');shared[c.group]=Number(c.loading);}
      const fitted=models.find(m=>m.id===c.model);if(c.model&&!fitted)throw Error('Refresh the fitted calibration models.');
      return [role,{source,sd:c.sdBand?reference(c.asset,Number(c.sdBand)):sd,shared_errors:shared,...(fitted?{bias_model:fitted.bias_model}:{}),quantity:d.quantity[j],unit:d.unit,sensor:sensor+'-'+product,evidence,scale,offset,...timing,
       ...(height?{datum}:{}),...(product==='radar_db_ratio'?{relative_orbit:Number(orbit),orbit_state:pass}:{}),
       ...(c.qa?{quality:{...reference(c.asset,Number(c.qa)),scheme:'binary'}}:{})}];
     });
    }))}))};
   setAttested(false);const result=await queueFusionCube(p.projectId!,p.token,payload);if(alive.current)setJob(result);
  });
 }
 return <details><summary>Temporal cube and physical sensor fusion</summary><fieldset disabled={blocked}>
  <p>Combine calibrated observations on one metric grid. Retain missing data and propagate supplied errors through each physical product and its UTC trend.</p>
  <button type="button" onClick={()=>void perform(async()=>{const r=await listFusionCalibrations(p.projectId!,p.token);if(alive.current){setModels(r.models);setAttested(false);}})}>Refresh checked calibration models</button>
  <label>Cube target grid<select value={target} onChange={e=>change(()=>setTarget(e.target.value))}><option value="">Choose projected metric raster</option>{assets.map(a=><option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
  {(Object.keys(definitions) as Product[]).map(k=><label className="gis-check" key={k}><input type="checkbox" checked={products.includes(k)} onChange={e=>change(()=>setProducts(old=>e.target.checked?[...old,k]:old.filter(x=>x!==k)))}/>{definitions[k].label}</label>)}
  <label>Calibrated sensor series name<input value={sensor} onChange={e=>change(()=>setSensor(e.target.value))}/></label>
  {products.includes('canopy_height')&&<label>Common height datum<input value={datum} onChange={e=>change(()=>setDatum(e.target.value))}/></label>}
  {products.includes('radar_db_ratio')&&<><label>Common SAR relative orbit<input type="number" min="1" max="175" value={orbit} onChange={e=>change(()=>setOrbit(e.target.value))}/></label><label>SAR pass<select value={pass} onChange={e=>change(()=>setPass(e.target.value))}><option value="ascending">Ascending</option><option value="descending">Descending</option></select></label></>}
  {epochs.map((e,i)=><details key={i} open={i===0}><summary>Observation {i+1}{e.date?' · '+e.date:''}</summary>
   <label>{'Observation '+(i+1)+' date'}<input type="date" value={e.date} onChange={v=>change(()=>setEpochs(old=>old.map((r,j)=>j===i?{...r,date:v.target.value}:r)))}/></label>
   {roles.map(role=>{const c=e.channels[role]??empty(),a=assets.find(v=>v.id===c.asset);const title='Observation '+(i+1)+' '+role.toUpperCase();return <fieldset key={role}><legend>{role.toUpperCase()}</legend>
    <label>{title+' asset'}<select value={c.asset} onChange={v=>update(i,role,selectedAsset(v.target.value,role))}><option value="">Select calibrated raster</option>{assets.map(x=><option key={x.id} value={x.id}>{x.name}</option>)}</select></label>
    <label>{title+' band'}<input type="number" min="1" max={a?.bands??1} value={c.band} onChange={v=>update(i,role,{...c,band:v.target.value})}/></label>
    <label>{title+' standard uncertainty'}<input type="number" min="0" step="any" value={c.sd} onChange={v=>update(i,role,{...c,sd:v.target.value})}/></label>
    <label>{title+' random uncertainty band (optional)'}<input type="number" min="1" max={a?.bands??1} value={c.sdBand} onChange={v=>update(i,role,{...c,sdBand:v.target.value})}/></label>
    <label>{title+' checked bias model'}<select value={c.model} onChange={v=>update(i,role,{...c,model:v.target.value})}><option value="">Already calibrated / no fitted model</option>{models.filter(m=>m.unit===definitions[products.find(p=>definitions[p].roles.includes(role))!].unit).map(m=><option key={m.id} value={m.id}>{m.id.slice(0,8)} · check RMSE {m.check.rmse.toPrecision(3)}</option>)}</select></label>
    {Object.entries(c.shared).map(([group,v])=><p key={group}>Shared coefficient error {group}: band {v.slice(1)}</p>)}
    <label>{title+' additional shared error group'}<input value={c.group} onChange={v=>update(i,role,{...c,group:v.target.value})}/></label>
    <label>{title+' signed shared standard loading'}<input type="number" step="any" value={c.loading} onChange={v=>update(i,role,{...c,loading:v.target.value})}/></label>
    <label>{title+' scale'}<input type="number" min="0" step="any" value={c.scale} onChange={v=>update(i,role,{...c,scale:v.target.value})}/></label>
    <label>{title+' offset'}<input type="number" step="any" value={c.offset} onChange={v=>update(i,role,{...c,offset:v.target.value})}/></label>
    <label>{title+' binary QA band (optional)'}<input type="number" min="1" max={a?.bands??1} value={c.qa} onChange={v=>update(i,role,{...c,qa:v.target.value})}/></label>
    {!['dtm','dsm'].includes(role)&&<label>{title+' actual UTC timestamp (if different)'}<input type="text" placeholder="YYYY-MM-DDTHH:mm:ssZ" value={c.time} onChange={v=>update(i,role,{...c,time:v.target.value})}/></label>}
   </fieldset>;})}
  </details>)}
  <button type="button" disabled={epochs.length>=64} onClick={()=>change(()=>setEpochs(old=>[...old,epoch()]))}>Add observation date</button>
  {epochs.length>3&&<button type="button" onClick={()=>change(()=>setEpochs(old=>old.slice(0,-1)))}>Remove last observation</button>}
  <label>Maximum observation pairing offset (hours)<input type="number" min="0" max="168" value={pairHours} onChange={e=>change(()=>setPairHours(e.target.value))}/></label>
  <label>Within-product error correlation<input type="number" min="-.999" max=".999" step=".01" value={pairRho} onChange={e=>change(()=>setPairRho(e.target.value))}/></label>
  <label>Between-date error correlation<input type="number" min={-1/(epochs.length-1)} max=".999" step=".01" value={timeRho} onChange={e=>change(()=>setTimeRho(e.target.value))}/></label>
  <label>Calibration and error evidence<textarea value={evidence} onChange={e=>change(()=>setEvidence(e.target.value))}/></label>
  <label>Processing workers<select value={workers} onChange={e=>change(()=>setWorkers(e.target.value))}>{[1,2,4,8].map(w=><option key={w}>{w}</option>)}</select></label>
  <p>Uncertainties use calibrated physical units. Height inputs are declared valid throughout the selected interval; their survey validity and correlated errors require evidence. Trend error bars are conditional on the supplied covariance.</p>
  <label className="gis-check"><input type="checkbox" checked={attested} onChange={e=>setAttested(e.target.checked)}/> Confirm physical roles, calibration, temporal validity and error model</label>
  <button type="button" disabled={blocked||!attested||!target||!products.length} onClick={()=>void submit()}>Build temporal fusion cube</button>
 </fieldset>
 {job&&<section aria-label="Temporal fusion job"><p role="status">Cube: {job.status}</p>{job.status==='failed'&&<p role="alert">{job.error}</p>}
  {running&&<button type="button" disabled={busy} onClick={()=>void perform(async()=>{const result=await cancelGISJob(p.projectId!,job.id);if(alive.current)setJob(result);})}>Cancel cube</button>}
  {job.status==='completed'&&<><p>Cube complete. Independent regional accuracy requires a separate holdout assessment.</p><button type="button" disabled={busy} onClick={()=>void perform(()=>downloadRemoteDiskJob(p.projectId!,job.id,'temporal-fusion.tif'))}>Download temporal cube</button><button type="button" disabled={busy} onClick={()=>void perform(async()=>{const a=await registerRemoteJobImagery(p.projectId!,job.id,p.token);if(alive.current)p.onCreated(a);})}>Add cube to research sources</button></>}
 </section>}{error&&<p role="alert">{error}</p>}
 </details>;
}
