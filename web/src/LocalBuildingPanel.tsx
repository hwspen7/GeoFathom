import {useEffect,useState} from 'react';
import EnglishFileInput from './EnglishFileInput';
import {saveFeatureBatch,queueGISJob,getGISJob,cancelGISJob,readBuildingArtifact,downloadBuildingArtifact,type GISJob,type RasterAsset} from './api';
import ScientificFigureStudio from './ScientificFigureStudio';
import {readLocalBuilding,type LocalBuilding} from './localBuildingArtifacts';

export default function LocalBuildingPanel(p:{projectId:string|null;image:RasterAsset|null;onPreview:(g:GeoJSON.Geometry[])=>void;onSaved:()=>void;token?:string}){
  const [manifest,setManifest]=useState<File|null>(null),[geo,setGeo]=useState<File|null>(null);
  const [result,setResult]=useState<LocalBuilding|null>(null),[page,setPage]=useState(0);
  const [saved,setSaved]=useState<number[]>([]),[busy,setBusy]=useState(false),[figures,setFigures]=useState(false);
  const [error,setError]=useState(''),[message,setMessage]=useState('');
  const [job,setJob]=useState<GISJob|null>(null);
  useEffect(()=>{
    if(!p.projectId||!job||!['queued','running'].includes(job.status))return;
    let active=true;
    const timer=window.setInterval(()=>{
      void getGISJob(p.projectId!,job.id).then(value=>{if(active)setJob(value);}).catch(e=>{if(active)setError(String(e));});
    },1500);
    return ()=>{active=false;window.clearInterval(timer);};
  },[p.projectId,job?.id,job?.status]);
  const [objective,setObjective]=useState<'coverage'|'footprints'|'comparison'>('footprints');
  const mode={coverage:'Fast',footprints:'Precision',comparison:'Research'}[objective];
  const pages=Math.max(1,Math.ceil((result?.features.length||0)/100));
  const selected=result?.features.slice(page*100,(page+1)*100)||[];
  async function work(fn:()=>Promise<void>){setBusy(true);setError('');setMessage('');try{await fn();}catch(e){setError(e instanceof Error?e.message:String(e));}finally{setBusy(false);}}
  function reset(){setResult(null);setPage(0);setSaved([]);setFigures(false);p.onPreview([]);}
  async function save(){
    if(!p.projectId||!result||!p.image||saved.includes(page))return;
    const rows=selected.map(f=>({name:'Building '+f.properties.instance_id,
      source:'GeoFathom local '+result.mode+' · '+result.model,geometry:f.geometry,
      properties:{...f.properties,source_type:'image_derived',source_images:[p.image!.id],
        source_sha256:result.sourceHash,external_receipt_sha256:result.receiptHash,
        external_footprint_sha256:result.geoHash,model_id:result.model,quality:'requires_user_review'}}));
    const response=await saveFeatureBatch(p.projectId,rows);
    setSaved(old=>[...old,page]);p.onSaved();setMessage('Saved '+response.created+' candidates for review.');
  }
  return <details><summary>Pretrained building workflows</summary>
    <div className="professional-form">
      <label>Objective<select aria-label="Local building objective" value={objective} onChange={e=>setObjective(e.target.value as typeof objective)}>
        <option value="coverage">Coverage</option><option value="footprints">Footprints</option><option value="comparison">Comparison</option>
      </select></label>
      <div className="raster-details">Recommended workflow: {mode}</div>
      <p className="project-hint">Fast uses UniBuild, Precision uses Pix2Poly, and Research compares local model outputs. Unified local manifests support the combined native recovery workflow, including disk-streamed scenes. Run the documented isolated local CLI; this panel can start an operator-reviewed local run or import results; it never accepts model code or weights. Recommendation is task-based, not a calibrated accuracy prediction.</p>
      <button disabled={busy||!p.projectId||!p.image?.sha256||!!job&&['queued','running'].includes(job.status)}
        onClick={()=>void work(async()=>{reset();setJob(await queueGISJob(p.projectId!,'building_unified',{image_id:p.image!.id},p.token||''));})}>
        Run unified building extraction</button>
      <p className="project-hint">Requires an operator-reviewed local model profile. No model installation or automatic training.</p>
      {job&&<div className="raster-details">Unified run: {job.status} · {job.progress}% {job.error||''}
        {['queued','running'].includes(job.status)&&<button disabled={busy} onClick={()=>void work(async()=>setJob(await cancelGISJob(p.projectId!,job.id)))}>Cancel unified run</button>}
        {job.status==='completed'&&<>
          <button disabled={busy||!p.image?.sha256} onClick={()=>void work(async()=>{
            const [m,g]=await Promise.all([readBuildingArtifact(p.projectId!,job.id,'manifest.json'),readBuildingArtifact(p.projectId!,job.id,'footprints.geojson')]);
            reset();setResult(await readLocalBuilding(m,g,p.image!.sha256!));
          })}>Preview unified result</button>
          {['manifest.json','footprints.geojson','instances.tif','mask.tif','building_geometry.csv'].map(asset=>
            <button key={asset} disabled={busy} onClick={()=>void work(()=>downloadBuildingArtifact(p.projectId!,job.id,asset))}>Download {asset}</button>)}
        </>}
      </div>}
      <label>Run manifest<EnglishFileInput aria-label="Local building manifest" accept=".json" disabled={busy}
        onChange={e=>{reset();setManifest(e.currentTarget.files?.[0]||null);}}/></label>
      <label>Footprints<EnglishFileInput aria-label="Local building footprints" accept=".geojson,.json" disabled={busy}
        onChange={e=>{reset();setGeo(e.currentTarget.files?.[0]||null);}}/></label>
      <button disabled={busy||!manifest||!geo||!p.image?.sha256} onClick={()=>void work(async()=>{
        reset();const value=await readLocalBuilding(manifest!,geo!,p.image!.sha256!);setResult(value);
        setMessage('Source and footprint checksum match. This does not authenticate upstream accuracy or the manifest author.');
      })}>Verify local result</button>
      {!p.image?.sha256&&<p className="project-hint">Select the exact source raster with a recorded SHA-256.</p>}
      {result&&<>
        <div className="raster-details" aria-label="Local building summary">{result.mode} · {result.model} · {result.features.length} buildings</div>
        <p className="project-hint">{result.validPixels} observed pixels · {result.unknownPixels} unknown pixels. Geometry remains a candidate; review before saving.</p>
        {result.disagreement!==null&&<p className="raster-details">Disagreement over union {(result.disagreement*100).toFixed(1)}% · not error probability.</p>}
        <div className="survey-action-bar">
          <button disabled={busy||page===0} onClick={()=>{setPage(n=>n-1);p.onPreview([]);}}>Previous</button>
          <span>Page {page+1} / {pages}</span>
          <button disabled={busy||page+1>=pages} onClick={()=>{setPage(n=>n+1);p.onPreview([]);}}>Next</button>
        </div>
        <div className="survey-action-bar">
          <button disabled={!selected.length} onClick={()=>p.onPreview(selected.map(f=>f.geometry))}>Preview page</button>
          <button disabled={busy||!selected.length||!p.projectId||saved.includes(page)} onClick={()=>void work(save)}>Save page ({selected.length})</button>
          <button onClick={()=>p.onPreview([])}>Clear preview</button>
        </div>
        <button disabled={!selected.length} onClick={()=>setFigures(true)}>Open page scientific figures</button>
      </>}
      {figures&&result&&<ScientificFigureStudio onClose={()=>setFigures(false)} source={{
        name:'Local '+result.mode+' building footprints',vectors:{type:'FeatureCollection',features:selected},
        csv:['building_id,pixel_area,area_m2,perimeter_m',...selected.map(f=>[f.properties.instance_id,f.properties.pixel_area,f.properties.area_m2,f.properties.perimeter_m].join(','))].join('\n'),
        provenance:{source_sha256:result.sourceHash,receipt_sha256:result.receiptHash,scope:'review_page',page:page+1},initialRecipe:'research_vector_map'}}/>}
      {message&&<p className="project-info">{message}</p>}
      {error&&<p role="alert">{error}</p>}
    </div>
  </details>;
}
