import {useEffect,useRef,useState} from 'react';
import {planRegionalSources,queueRegionalSources,registerRegionalSources,queueFusionCalibration,getGISJob,cancelGISJob,downloadRemoteDiskJob,registerRemoteJobImagery,type RegionalSourcePlan,type GISJob,type RasterAsset} from './api';
type Props={projectId:string|null;token:string;assets:RasterAsset[];disabled:boolean;onCreated:(a:RasterAsset)=>void};
export default function ResearchFusionPreparation(p:Props){
 const [region,setRegion]=useState({bbox:'',start:'',end:'',epochs:'3',resolution:'10',cloud:'10',coverage:'.8',budget:'256',pairHours:'72'}),[sar,setSar]=useState(false);
 const [cal,setCal]=useState({source:'',reference:'',controls:'',sourceBand:'1',referenceBand:'1',controlBand:'1',unit:'reflectance',datum:'',sourceSd:'',referenceSd:'',rmse:'',registration:'0',dataset:'',provenance:'',mode:'offset'});
 const [plan,setPlan]=useState<RegionalSourcePlan|null>(null),[approved,setApproved]=useState(false),[calApproved,setCalApproved]=useState(false),[job,setJob]=useState<GISJob|null>(null);
 const [busy,setBusy]=useState(false),[error,setError]=useState('');const lock=useRef(false),alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 const running=Boolean(job&&['queued','running'].includes(job.status)),blocked=p.disabled||busy||running||!p.projectId||!p.token;
 useEffect(()=>{
  if(!p.projectId||!job||!['queued','running'].includes(job.status))return;
  let stopped=false;const timer=setInterval(()=>{void getGISJob(p.projectId!,job.id).then(j=>{if(!stopped)setJob(j);}).catch(e=>{if(!stopped)setError(String(e));});},1000);
  return()=>{stopped=true;clearInterval(timer);};
 },[p.projectId,job?.id,job?.status]);
 async function perform(fn:()=>Promise<void>){if(lock.current)return;lock.current=true;setBusy(true);setError('');try{await fn();}catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{lock.current=false;if(alive.current)setBusy(false);}}
 function regionalChange(fn:()=>void){fn();setPlan(null);setApproved(false);setError('');}
 function updateCal(key:keyof typeof cal,value:string){setCal(old=>({...old,[key]:value}));setCalApproved(false);setError('');}
 const assets=p.assets.filter(a=>/^[0-9a-f]{64}$/.test(a.sha256??''));
 function ref(id:string,band:string){const a=assets.find(x=>x.id===id),b=Number(band);if(!a||!Number.isInteger(b)||b<1||b>a.bands)throw Error('Select a registered raster and valid band.');return {image_id:id,sha256:a.sha256,band:b};}
 const calSelect=(label:string,key:keyof typeof cal,options:Array<[string,string]>)=><label>{label}<select aria-label={label} value={cal[key]} onChange={e=>updateCal(key,e.target.value)}>{options.map(([value,title])=><option key={value} value={value}>{title}</option>)}</select></label>;
 return <details><summary>Regional preparation and independent calibration</summary>
 <fieldset disabled={blocked}><legend>Prepare a dated regional source bundle</legend>
 <p>Choose an area up to 0.2° per side and an interval up to 350 days. Review one-platform dates before transfer. Actual cloud-free coverage is checked during preparation.</p>
 {([['bbox','Regional WGS84 bounds','text'],['start','Regional start date','date'],['end','Regional end date','date'],['epochs','Regional observation count','number'],['resolution','Regional grid spacing (m)','number'],['cloud','Maximum catalog cloud percent','number'],['coverage','Minimum actual valid fraction','number'],['budget','Regional transfer budget (MiB)','number'],['pairHours','Maximum radar pairing offset (hours)','number']] as const).map(([key,label,type])=><label key={key}>{label}<input type={type} step="any" value={region[key]} onChange={e=>regionalChange(()=>setRegion(old=>({...old,[key]:e.target.value})))}/></label>)}
 <label className="gis-check"><input type="checkbox" checked={sar} onChange={e=>regionalChange(()=>setSar(e.target.checked))}/> Include uniquely matched radar observations</label>
 <button type="button" onClick={()=>void perform(async()=>{
  const bounds=region.bbox.split(',').map(x=>Number(x.trim()));if(bounds.length!==4||bounds.some(x=>!Number.isFinite(x))||!region.start||!region.end)throw Error('Specify four finite bounds and ordered dates.');
  const result=await planRegionalSources(p.projectId!,p.token,{bbox:bounds,start:region.start+'T00:00:00Z',end:region.end+'T23:59:59Z',epochs:Number(region.epochs),resolution_m:Number(region.resolution),maximum_scene_cloud:Number(region.cloud),minimum_valid_fraction:Number(region.coverage),download_budget_mb:Number(region.budget),include_dem:true,include_sar:sar,maximum_sar_time_offset_hours:Number(region.pairHours)});
  if(alive.current){setPlan(result);setApproved(false);}
 })}>Plan regional acquisitions</button>
 {plan&&<section aria-label="Reviewed regional source plan"><p>{plan.selected_platform} · {plan.asset_count} source assets</p><ol>{plan.epochs.map(e=><li key={e.datetime}>{e.datetime}</li>)}</ol><p>{plan.qualification}</p>{Object.values(plan.catalog_exhaustive).some(x=>!x)&&<p>Catalog search reached its page bound; selected dates do not represent every available scene.</p>}
 <label className="gis-check"><input type="checkbox" checked={approved} onChange={e=>setApproved(e.target.checked)}/> Confirm these acquisition dates and transfer budget</label>
 <button type="button" disabled={!approved} onClick={()=>void perform(async()=>{setApproved(false);const j=await queueRegionalSources(p.projectId!,p.token,plan);if(alive.current)setJob(j);})}>Prepare approved regional sources</button></section>}
 </fieldset>
 <fieldset disabled={blocked}><legend>Calibrate against independent controls</legend>
 <p>Control raster codes: 1 fit, 2 independent spatial check, 0 unused. Fit/check occupy separate blocks with an exclusion buffer. Shared coefficient errors remain correlated when reusing a model.</p>
 {([['source','Calibration candidate raster'],['reference','Independent reference raster'],['controls','Spatial control roles raster']] as const).map(([key,label])=><div key={key}>{calSelect(label,key,[['','Choose raster'],...assets.map(a=>[a.id,a.name] as [string,string])])}</div>)}
 {([['sourceBand','Calibration candidate band'],['referenceBand','Independent reference band'],['controlBand','Spatial control roles band'],['sourceSd','Candidate random standard uncertainty'],['referenceSd','Reference standard uncertainty'],['rmse','Predeclared maximum check RMSE'],['registration','Horizontal registration uncertainty (m)']] as const).map(([key,label])=><label key={key}>{label}<input type="number" min="0" step="any" value={cal[key]} onChange={e=>updateCal(key,e.target.value)}/></label>)}
 {calSelect('Calibration physical unit','unit',[['reflectance','Reflectance'],['linear_power','Linear power'],['m','Height (m)']])}
 {cal.unit==='m'&&<label>Calibration vertical datum<input value={cal.datum} onChange={e=>updateCal('datum',e.target.value)}/></label>}
 {calSelect('Calibration model','mode',[['offset','Offset'],['affine','Gain and offset']])}
 <label>Independent calibration dataset ID<input value={cal.dataset} onChange={e=>updateCal('dataset',e.target.value)}/></label>
 <label>Reference collection and independence evidence<textarea value={cal.provenance} onChange={e=>updateCal('provenance',e.target.value)}/></label>
 <label className="gis-check"><input type="checkbox" checked={calApproved} onChange={e=>setCalApproved(e.target.checked)}/> Confirm independent controls, error units and frozen acceptance threshold</label>
 <button type="button" disabled={!calApproved} onClick={()=>void perform(async()=>{
  const payload={source:ref(cal.source,cal.sourceBand),reference:ref(cal.reference,cal.referenceBand),controls:ref(cal.controls,cal.controlBand),unit:cal.unit,...(cal.unit==='m'?{datum:cal.datum}:{}),source_sd:Number(cal.sourceSd),reference_sd:Number(cal.referenceSd),maximum_check_rmse:Number(cal.rmse),horizontal_sd_m:Number(cal.registration),mode:cal.mode,reference_dataset_id:cal.dataset,reference_provenance:cal.provenance};
  setCalApproved(false);const j=await queueFusionCalibration(p.projectId!,p.token,payload);if(alive.current)setJob(j);
 })}>Fit and independently check calibration</button></fieldset>
 {job&&<section aria-label="Fusion preparation job"><p role="status">{job.kind==='regional_acquisition'?'Regional preparation':'Calibration'}: {job.status}</p>{job.status==='failed'&&<p role="alert">{job.error}</p>}
 {running&&<button type="button" disabled={busy} onClick={()=>void perform(async()=>{const j=await cancelGISJob(p.projectId!,job.id);if(alive.current)setJob(j);})}>Cancel source preparation</button>}
 {job.status==='completed'&&<><button type="button" disabled={busy} onClick={()=>void perform(()=>downloadRemoteDiskJob(p.projectId!,job.id,job.kind==='regional_acquisition'?'regional-sources.zip':'calibrated-observation.tif'))}>Download prepared result</button>
 <button type="button" disabled={busy} onClick={()=>void perform(async()=>{
  const created=job.kind==='regional_acquisition'?(await registerRegionalSources(p.projectId!,p.token,job.id)).assets:[await registerRemoteJobImagery(p.projectId!,job.id,p.token)];if(alive.current)created.forEach(p.onCreated);
 })}>Add prepared assets to research sources</button></>}
 </section>}{error&&<p role="alert">{error}</p>}
 </details>;
}
