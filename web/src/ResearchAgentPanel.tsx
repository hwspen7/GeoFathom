import {useEffect,useState,useRef} from 'react';
import {createPortal} from 'react-dom';
import ResearchEvidenceView from './ResearchEvidenceView';
import ResearchFigureGallery from './ResearchFigureGallery';
import ResearchFigureLibrary from './ResearchFigureLibrary';
import ResearchEvidenceFigures from './ResearchEvidenceFigures';
import GuidedParameters,{numericOptions,validOptions} from './GuidedParameters';
import CopilotAssessmentView from './CopilotAssessmentView';
import ResearchAlignment from './ResearchAlignment';
import ResearchDataAcquisition from './ResearchDataAcquisition';
import ResearchTrustedSources from './ResearchTrustedSources';
import ResearchStormScenario from './ResearchStormScenario';
import ResearchElevationSource from './ResearchElevationSource';
import ResearchFusionCube from './ResearchFusionCube';
import ResearchFusionPreparation from './ResearchFusionPreparation';
import ResearchNativeOpticalStack from './ResearchNativeOpticalStack';
import ResearchCampaignView from './ResearchCampaignView';
import ResearchSourcePreparation from './ResearchSourcePreparation';
import ResearchMission,{MissionResults} from './ResearchMission';
import {designResearch,assessResearchDesign,prepareResearchExperiment,prepareResearchFactorial,type ResearchFactorialFamily,type ResearchExperimentFamily,type ResearchDesign} from './api';
import {recommendResearchWorkflow,checkResearchReadiness,type CopilotIntent,type CopilotReadiness,type ResearchMapPreview,listResearchClouds,uploadResearchCloud,type ResearchCloud,proposeRevision,approveRevision,type RevisionProposal,type RevisionReceipt,reviewResearch,type ResearchReview,type ResearchDecisions,type ResearchOptimizationResult,type ResearchHoldoutResult,listImagery,getVisionModels,proposeResearch,approveResearch,researchRuns,researchRun,researchAction,researchReport,downloadResearchReport,getGISJob,downloadBuildingArtifact,type RasterAsset,type VisionModel,type ResearchContext,type ResearchProposal,type ResearchPreset,type ResearchRun} from './api';

interface Props {
 projectId:string|null;modelId:string;area:GeoJSON.Geometry|null;
 imageId:string|null;demId:string|null;layers:{id:string;name:string}[];active:boolean;resultsTarget:HTMLElement|null;onPreview:(value:GeoJSON.Geometry[])=>void;onResearchMap:(value:ResearchMapPreview|null)=>void;
}
const terminal=(status:string)=>['completed','failed','cancelled'].includes(status);
const message=(error:unknown)=>error instanceof Error?error.message:String(error);
function saveJson(data:unknown,name:string){
 const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=name;
 document.body.appendChild(a);a.click();a.remove();window.setTimeout(()=>URL.revokeObjectURL(url),1000);
}
export default function ResearchAgentPanel(p:Props){
 const [intentMode,setIntentMode]=useState<'provider'|'offline'>('provider');
 const [open,setOpen]=useState(false),[question,setQuestion]=useState(''),[token,setToken]=useState('');
 const [intent,setIntent]=useState<CopilotIntent|null>(null),[readiness,setReadiness]=useState<CopilotReadiness|null>(null);
 const guidedTasks:ResearchPreset[]=['vector_review','site_assessment','terrain_research','hydrology_research','natural_uncertainty','drainage_screening','optical_ecology','landscape_research','terrain_ecology','natural_site_diagnosis','landcover_model','raster_spatial','raster_temporal','lidar_research','network_review','building_inventory'];
 const [factorial,setFactorial]=useState<ResearchFactorialFamily>('runoff_factorial');
 const [experiment,setExperiment]=useState<ResearchExperimentFamily>('routing');
 const [design,setDesign]=useState<ResearchDesign|null>(null),[designGeneration,setDesignGeneration]=useState(-1);
 const [parameterValues,setParameterValues]=useState<Record<string,string>>({});
 const [preset,setPreset]=useState<ResearchPreset|''>(''),[models,setModels]=useState<VisionModel[]>([]),[assets,setAssets]=useState<RasterAsset[]>([]);
 const [modelIds,setModelIds]=useState<string[]>([]),[image,setImage]=useState(''),[dem,setDem]=useState(''),[after,setAfter]=useState('');
 const [reference,setReference]=useState(''),[referenceConfirmed,setReferenceConfirmed]=useState(false),[memory,setMemory]=useState('64');
 const [holdoutConfirmed,setHoldoutConfirmed]=useState(false);
 const [holdoutResult,setHoldoutResult]=useState<ResearchHoldoutResult|null>(null);
 const [network,setNetwork]=useState(''),[networkConfirmed,setNetworkConfirmed]=useState(false);
 const [inputTab,setInputTab]=useState<'question'|'sources'|'history'>('question');
 const [resultTab,setResultTab]=useState<'overview'|'evidence'|'exports'>('overview');
 const [selectedStep,setSelectedStep]=useState('');
 const [review,setReview]=useState<ResearchReview|null>(null),[reviewQuestion,setReviewQuestion]=useState(''),[parentRun,setParentRun]=useState<string|null>(null);
 const [showReview,setShowReview]=useState(false);
 const [showRevision,setShowRevision]=useState(false),[revisionProposal,setRevisionProposal]=useState<RevisionProposal|null>(null);
 const [revisionTools,setRevisionTools]=useState<string[]>(['measure','spatial_select','spatial_statistics','topology_qa']);
 const [revisionJobs,setRevisionJobs]=useState('3'),[revisionPasses,setRevisionPasses]=useState('0');
 const [decisions,setDecisions]=useState<ResearchDecisions|null>(null);
 const [optimizationResult,setOptimizationResult]=useState<ResearchOptimizationResult|null>(null);
 const [decisionError,setDecisionError]=useState('');
 const [decisionRefresh,setDecisionRefresh]=useState(0);
 const [clouds,setClouds]=useState<ResearchCloud[]>([]),[cloud,setCloud]=useState(''),[referenceCloud,setReferenceCloud]=useState(''),[cloudFile,setCloudFile]=useState<File|null>(null),[cloudEpsg,setCloudEpsg]=useState(''),[cloudDatum,setCloudDatum]=useState('');
 useEffect(()=>{setCloud('');setReferenceCloud('');setClouds([]);setCloudFile(null);if(!p.projectId||!token||!open)return;let disposed=false;listResearchClouds(p.projectId,token).then(x=>{if(!disposed)setClouds(x);}).catch(e=>{if(!disposed)setError(message(e));});return()=>{disposed=true;};},[p.projectId,token,open]);
 const [rasterConfirmed,setRasterConfirmed]=useState(false),[rasterMode,setRasterMode]=useState<'categorical'|'continuous'|'timeseries'|'multiband'>('categorical'),[rasterBands,setRasterBands]=useState('1'),[rasterUnit,setRasterUnit]=useState('class code'),[rasterTimes,setRasterTimes]=useState(''),[wavelengths,setWavelengths]=useState('');
 const preparedRaster=useRef<NonNullable<ResearchContext['raster_config']>|null>(null);
 useEffect(()=>{const cfg=preparedRaster.current;preparedRaster.current=null;
   if(cfg){setRasterMode(cfg.mode);setRasterBands(cfg.bands.join(','));setRasterUnit(cfg.unit);setRasterTimes(cfg.times_days.join(','));setWavelengths((cfg.wavelengths_nm??[]).join(','));setRasterConfirmed(true);}
   else setRasterConfirmed(false);
 },[image,after]);
 const [opticalConfirmed,setOpticalConfirmed]=useState(false),[opticalBands,setOpticalBands]=useState<Record<string,string>>({}),[qaBand,setQaBand]=useState(''),[qaScheme,setQaScheme]=useState<'sentinel_clear'|'landsat_clear'|'binary'>('binary'),[clearAttested,setClearAttested]=useState(false);
 const preparedOptical=useRef<{image:string;config:NonNullable<ResearchContext['optical_config']>}|null>(null);
 useEffect(()=>{
   const prepared=preparedOptical.current;preparedOptical.current=null;
   if(prepared&&prepared.image===image){const c=prepared.config;
     setOpticalBands(Object.fromEntries(Object.entries(c.bands).map(([k,v])=>[k,String(v)])));
     setQaBand(c.qa_band===null?'':String(c.qa_band));setQaScheme(c.qa_scheme??'binary');
     setOpticalConfirmed(c.reflectance_confirmed);setClearAttested(c.clear_attested);
   }else{setOpticalConfirmed(false);setClearAttested(false);}
 },[image,after]);
 const [meter,setMeter]=useState(false),[spectral,setSpectral]=useState(false),[index,setIndex]=useState<'ndvi'|'ndwi'>('ndvi'),[first,setFirst]=useState('4'),[second,setSecond]=useState('3');
 const approvalRequest=useRef<string|null>(null);
 const [proposal,setProposal]=useState<ResearchProposal|null>(null),[approvedInput,setApprovedInput]=useState<{question:string;context:ResearchContext}|null>(null);
 const [run,setRun]=useState<ResearchRun|null>(null),[history,setHistory]=useState<{id:string;status:string;created_at:string}[]>([]);
 const [busy,setBusy]=useState(false),[paused,setPaused]=useState(false),[error,setError]=useState('');
 const alive=useRef(true);
 const revision=useRef(0);
 const areaKey=JSON.stringify(p.area);
 useEffect(()=>{invalidate();},[areaKey,p.modelId,p.imageId,p.demId,p.projectId,token]);
 useEffect(()=>{setHoldoutConfirmed(false);},[areaKey,image,reference,memory,JSON.stringify(modelIds)]);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 useEffect(()=>{
   if(!open)return;
   let disposed=false;
   Promise.all([listImagery(),getVisionModels()]).then(([a,m])=>{
     if(!disposed){setAssets(a);setModels(m.models.filter(x=>x.task==='building_extraction'));}
   }).catch(e=>{if(!disposed)setError(message(e));});
   return()=>{disposed=true;};
 },[open]);
 useEffect(()=>{setImage(p.imageId??'');},[p.imageId]);
 useEffect(()=>{setDem(p.demId??'');setMeter(false);},[p.demId]);
 useEffect(()=>{
   if(!p.projectId||!token||!run||terminal(run.status)||paused||busy)return;
   let disposed=false;
   const timer=window.setTimeout(()=>{
     (run.autonomous?researchRun(p.projectId!,token,run.id):researchAction(p.projectId!,token,run.id,'advance')).then(value=>{if(!disposed)setRun(value);})
       .catch(e=>{if(!disposed){setPaused(true);setError(message(e));}});
   },750);
   return()=>{disposed=true;window.clearTimeout(timer);};
 },[p.projectId,token,run,paused,busy]);
 async function perform(action:()=>Promise<void>){
   setBusy(true);setError('');
   try{await action();}catch(e){if(alive.current)setError(message(e));}
   finally{if(alive.current)setBusy(false);}
 }
 function context():ResearchContext {
   if(!p.area||!['Polygon','MultiPolygon'].includes(p.area.type))throw new Error('Select or draw a polygon study area.');
   return {area:structuredClone(p.area),image_id:image||null,dem_id:dem||null,after_image_id:after||null,
     dem_meters_confirmed:meter,model_ids:modelIds.slice(),
     spectral_bands:spectral?{index,first_band:Number(first),second_band:Number(second)}:null,
     cloud_id:cloud||null,reference_cloud_id:referenceCloud||null,
     raster_config:rasterConfirmed?{mode:rasterMode,bands:rasterBands.split(',').map(x=>Number(x.trim())),unit:rasterUnit,semantics_confirmed:true,times_days:rasterMode==='timeseries'?rasterTimes.split(',').map(x=>Number(x.trim())):[],wavelengths_nm:rasterMode==='multiband'&&wavelengths.trim()?wavelengths.split(',').map(x=>Number(x.trim())):[]}:null,
     optical_config:opticalConfirmed?{bands:Object.fromEntries(Object.entries(opticalBands).filter(([,v])=>v!=='').map(([k,v])=>[k,Number(v)])),reflectance_confirmed:true,qa_band:qaBand?Number(qaBand):null,qa_scheme:qaBand?qaScheme:null,clear_attested:clearAttested}:null,
     full_image_spectral_confirmed:spectral,reference_layer_id:reference||null,
     reference_complete_confirmed:referenceConfirmed,holdout_unused_confirmed:preset==='building_holdout'&&holdoutConfirmed,memory_mb:Number(memory),network_layer_id:network||null,network_topology_confirmed:networkConfirmed};
 }
 useEffect(()=>{setParameterValues({});},[preset]);
 function invalidate(){approvalRequest.current=null;revision.current++;setIntent(null);setReadiness(null);setProposal(null);setApprovedInput(null);}
 const validArea=p.area&&['Polygon','MultiPolygon'].includes(p.area.type);
 useEffect(()=>{setDesign(null);setDesignGeneration(-1);},[question,areaKey,p.modelId,p.projectId,token,parentRun,preset]);
 const ready=Boolean(p.projectId&&token&&validArea&&question.trim().length>=2&&!busy);
 useEffect(()=>{setReview(null);setReviewQuestion('');setShowReview(false);},[run?.id,run?.status]);
 const hasDecisions=Boolean(run?.plan.hypotheses?.length||run?.plan.model_selection);
 const hasOptimization=Boolean(run?.plan.optimization);
 const hasHoldout=Boolean(run?.plan.holdout);
 useEffect(()=>{
   setDecisions(null);setOptimizationResult(null);setHoldoutResult(null);setDecisionError('');
   if(!p.projectId||!token||!run||(!hasDecisions&&!hasOptimization&&!hasHoldout)||!terminal(run.status))return;
   let disposed=false;
   researchReport(p.projectId,token,run.id).then(value=>{
     if(!disposed){setDecisions((value.decisions as ResearchDecisions|undefined)??null);setOptimizationResult((value.optimization as ResearchOptimizationResult|undefined)??null);setHoldoutResult((value.holdout_validation as ResearchHoldoutResult|undefined)??null);}
   }).catch(e=>{if(!disposed)setDecisionError(message(e));});
   return()=>{disposed=true;};
 },[p.projectId,token,run?.id,run?.status,hasDecisions,hasOptimization,hasHoldout,decisionRefresh]);
 useEffect(()=>{setShowRevision(false);setRevisionProposal(null);},[run?.id]);
 const receipt=run?.context.revision_receipt as RevisionReceipt|undefined;
 const revisionEligible=Boolean(run&&['completed','failed'].includes(run.status)&&!run.plan.holdout&&(receipt?.round??0)<3);
 const revisionToolOptions=['measure','spatial_select','spatial_statistics','topology_qa','terrain_summary','terrain_sensitivity','terrain_autocorrelation','terrain_morphology','hydrology_conditioning','hydrology_flow','hydrology_network','terrain_multiscale','terrain_uncertainty','hydrology_sensitivity','hydrology_runoff_scenario','hydrology_hand','hydrology_diffusive_wave','distributed_runoff','lidar_quality','lidar_geometry','lidar_canopy','lidar_surface_change','lidar_registration','lidar_covariance_change','lidar_stream_radius','terrain_optical_association','landcover_classification','optical_profile','optical_change','landscape_metrics','landcover_transition','landcover_agreement','raster_spatial_stat','raster_association','raster_trend','raster_seasonal_break','sar_coherence','hyperspectral_absorption','sensor_fusion','raster_kriging','spatial_error_model','raster_local_hotspots','raster_forecast','raster_temporal_inference','spectral_index','spectral_change','building_extraction','building_statistics','building_terrain','building_reference_validation','building_sensitivity','network_topology'];
 async function requestRevision(execute:boolean){
   if(!run||!p.projectId)return;
   const envelope={allowed_tools:revisionTools.slice(),max_new_jobs:Number(revisionJobs),max_model_passes:Number(revisionPasses)};
   await perform(async()=>{const value=await proposeRevision(p.projectId!,token,run.id,p.modelId,envelope,execute);if(!alive.current)return;if(value.run){setRun(value.run);setPaused(false);setResultTab('overview');setSelectedStep('');}else setRevisionProposal(value.proposal);});
 }
 const execution=run&&<section aria-label="Research execution" className="research-results unified-result-summary">
    <div className="section-heading">Research results</div><h3>{run.plan.title}</h3>
    <p role="status" className="research-status">Research status: {run.status}</p>
    <progress max={1} value={run.progress} aria-label="Research progress"/>
    <div className="research-metrics"><div><small>Completed</small><strong>{Object.values(run.steps).filter(s=>s.status==='completed').length}/{run.plan.steps.length}</strong></div><div><small>Failed / blocked</small><strong>{Object.values(run.steps).filter(s=>['failed','blocked'].includes(s.status)).length}</strong></div><div><small>Progress</small><strong>{Math.round(run.progress*100)}%</strong></div></div>
    <div className="research-tabs" role="group" aria-label="Research result view">{(['overview','evidence','exports'] as const).map(t=><button type="button" key={t} aria-pressed={resultTab===t} onClick={()=>setResultTab(t)}>{t==='overview'?'Overview':t==='evidence'?'Evidence':'Export'}</button>)}</div>
    {resultTab==='overview'&&terminal(run.status)&&p.projectId&&token&&<CopilotAssessmentView key={run.id+run.status} projectId={p.projectId} token={token} runId={run.id} status={run.status} onInspect={sid=>{setSelectedStep(sid);setResultTab('evidence');}}/>}
    {resultTab==='overview'&&receipt&&<section aria-label="DAG revision lineage" className="research-step"><strong>Revision {receipt.round}</strong><p>Reused checkpoints: {Object.keys(receipt.checkpoints).join(', ')||'None'}</p><p>New jobs: {receipt.new_jobs} · model passes: {receipt.model_passes} · lineage jobs: {receipt.cumulative_new_jobs}/12 · lineage model passes: {receipt.cumulative_model_passes}/12</p><p>{receipt.qualification}</p><details><summary>Parent evidence identity</summary><p>{receipt.parent_report_sha256}</p></details></section>}
    {resultTab==='overview'&&terminal(run.status)&&p.projectId&&token&&run.plan.steps[0]?.id==='factorial_0'&&['hydrology_runoff_scenario','optical_profile'].includes(run.plan.steps[0].tool)&&<ResearchCampaignView key={p.projectId+':'+token+':'+run.id} projectId={p.projectId} token={token} runId={run.id} disabled={busy} onCreated={value=>{setRun(value);setPaused(false);setResultTab('overview');setSelectedStep('');}}/>}
    {resultTab==='overview'&&revisionEligible&&<section aria-label="Dynamic DAG revision" className="research-step">
      <button type="button" aria-expanded={showRevision} disabled={busy} onClick={()=>setShowRevision(v=>!v)}>Dynamic DAG revision</button>
      {showRevision&&<><p>Use verified completed evidence or failure classifications to propose new steps. Existing inputs, original decisions and completed checkpoints remain unchanged.</p>
      <fieldset disabled={busy}><legend>Authorized new tools</legend>{revisionToolOptions.map(tool=><label key={tool} className="gis-check"><input type="checkbox" checked={revisionTools.includes(tool)} onChange={e=>{setRevisionTools(old=>e.target.checked?[...old,tool]:old.filter(t=>t!==tool));setRevisionProposal(null);}}/>{tool.replaceAll('_',' ')}</label>)}</fieldset>
      <label>Additional job budget<select aria-label="Revision job budget" disabled={busy} value={revisionJobs} onChange={e=>{setRevisionJobs(e.target.value);setRevisionProposal(null);}}>{[1,2,3,4,5,6].map(n=><option key={n} value={n}>{n}</option>)}</select></label>
      <label>Additional model-pass budget<select aria-label="Revision model pass budget" disabled={busy} value={revisionPasses} onChange={e=>{setRevisionPasses(e.target.value);setRevisionProposal(null);}}>{[0,1,2,3,4,6,8,12].map(n=><option key={n} value={n}>{n}</option>)}</select></label>
      <p>Only frozen data and models are available. The selected language model receives step names, parameters and verified metrics, not coordinates or raw errors.</p>
      <button type="button" disabled={busy||!token||!revisionTools.length} onClick={()=>void requestRevision(false)}>Propose DAG revision</button>
      <button type="button" disabled={busy||!token||!revisionTools.length} onClick={()=>void requestRevision(true)}>Authorize and execute one revision</button>
      {revisionProposal&&<section aria-label="Proposed DAG revision" className="research-step"><strong>{revisionProposal.plan.title}</strong><p>Proposed rationale: {revisionProposal.context.revision_receipt.patch.reason}</p><p>Evidence cited: {revisionProposal.context.revision_receipt.patch.evidence_steps.join(', ')}</p><p>Lineage after approval: {revisionProposal.context.revision_receipt.cumulative_new_jobs}/12 jobs · {revisionProposal.context.revision_receipt.cumulative_model_passes}/12 model passes</p><p>Parent steps not carried forward: {run.plan.steps.filter(s=>!Object.prototype.hasOwnProperty.call(revisionProposal.context.revision_receipt.checkpoints,s.id)).map(s=>s.id).join(', ')||'None'}. Historical results are unchanged.</p><p>Reused: {Object.keys(revisionProposal.context.revision_receipt.checkpoints).join(', ')||'None'} · new jobs: {revisionProposal.context.revision_receipt.new_jobs} · model passes: {revisionProposal.context.revision_receipt.model_passes}</p>{revisionProposal.context.revision_receipt.patch.steps.map(s=><div key={s.id}><strong>{s.id} · {s.tool.replaceAll('_',' ')}</strong><p>After: {s.depends_on.join(', ')||'Independent root'}</p><pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{JSON.stringify(s.params,null,2)}</pre></div>)}<button type="button" disabled={busy} onClick={()=>void perform(async()=>{const value=await approveRevision(p.projectId!,token,run.id,revisionProposal);if(alive.current){setRun(value);setPaused(false);setResultTab('overview');setSelectedStep('');}})}>Approve DAG revision</button></section>}
      </>}
    </section>}
    {resultTab==='overview'&&run.plan.optimization&&<section aria-label="Adaptive optimization" className="research-step">
      <strong>Adaptive optimization</strong><p>Reserved trials: {Object.values(run.steps).filter(s=>s.optimization_trial).length}/{run.plan.optimization.max_trials} · job budget: {2*run.plan.optimization.max_trials}</p>
      {run.plan.steps.filter(s=>run.steps[s.id].optimization_trial).sort((a,b)=>run.steps[a.id].optimization_trial!.round-run.steps[b.id].optimization_trial!.round).map(s=>{
        const node=run.steps[s.id];const validation=run.plan.steps.find(x=>x.tool==='building_reference_validation'&&x.params.source_step===s.id);
        const result=validation?run.steps[validation.id]:null;
        return <div key={s.id} className="research-step"><strong>Round {node.optimization_trial!.round} · {s.id}</strong><p>{node.optimization_trial!.reason}</p><p>Extraction: {node.status} · Validation: {result?.status??'unavailable'}</p>
          {result?.metrics&&<dl>{Object.entries(result.metrics).filter(([k])=>['f1','precision','recall','matched','references'].includes(k)).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v.toLocaleString(undefined,{maximumFractionDigits:4})}</dd></div>)}</dl>}</div>;
      })}
      {terminal(run.status)&&!optimizationResult&&!decisionError&&<p>Verifying optimization evidence…</p>}
      {decisionError&&<><p role="alert">{decisionError}</p><button type="button" onClick={()=>setDecisionRefresh(v=>v+1)}>Reload optimization evidence</button></>}
      {optimizationResult&&<><p>Stop: {optimizationResult.stop_reason?.replaceAll('_',' ')??'not recorded'}</p><p>Incumbent: {optimizationResult.incumbent??'None'}</p><p>{optimizationResult.diagnosis}</p>
        {optimizationResult.model_pass_budget!==undefined&&<p>Reserved model passes: {optimizationResult.reserved_model_passes}/{optimizationResult.model_pass_budget}</p>}
        {optimizationResult.observed_job_latency_seconds!==undefined&&<p>Observed job latency: {optimizationResult.observed_job_latency_seconds.toFixed(2)} s (includes queue time)</p>}
        {optimizationResult.pareto_steps&&<p>Non-dominated candidates: {optimizationResult.pareto_steps.join(', ')||'None'}</p>}
        {Boolean(optimizationResult.objective_history?.length)&&<details><summary>Objective convergence</summary>{optimizationResult.objective_history?.map(h=><div key={h.step} className="research-step"><strong>{h.step}</strong><p>Maximum deficit: {h.maximum_deficit.toFixed(4)} · Total deficit: {h.total_deficit.toFixed(4)}</p><p>{h.meaningful_gain?'Meaningful improvement':'Baseline or no meaningful improvement'} · Stale rounds: {h.rounds_without_gain}</p><dl>{Object.entries(h.deficits).map(([k,v])=><div key={k}><dt>{k.replaceAll('_',' ')}</dt><dd>{v.toFixed(4)}</dd></div>)}</dl></div>)}</details>}
        {optimizationResult.comparison?.candidates.map(c=><div key={c.step} className="research-step"><strong>{c.step}</strong><p>F1: {c.f1?.toFixed(4)??'unavailable'} · P: {c.precision?.toFixed(4)??'unavailable'} · R: {c.recall?.toFixed(4)??'unavailable'}</p>{c.size_strata?.map(g=><p key={g.size}>{g.size.replaceAll('_',' ')}: {g.matched}/{g.references}</p>)}</div>)}
        {optimizationResult.comparison?.spatial_block_recall&&<details><summary>Spatial block recall sensitivity</summary>{optimizationResult.comparison.spatial_block_recall.comparisons.map(s=><div key={s.a+':'+s.b+':'+s.scale_m} className="research-step"><strong>{s.a} vs {s.b} · {s.scale_m} m</strong><p>{s.blocks} occupied blocks · {s.informative_blocks} informative · {s.status}</p>{s.reason&&<p>{s.reason}</p>}{s.p_block_exact!==undefined&&<p>Block exact p: {s.p_block_exact.toPrecision(4)} · Holm p: {s.p_block_holm?.toPrecision(4)}</p>}</div>)}<p>{optimizationResult.comparison.spatial_block_recall.qualification}</p></details>}
        <p>{optimizationResult.qualification}</p>{run.status==='completed'&&optimizationResult.incumbent&&['target_met','plateau','trial_budget_exhausted','model_pass_budget_exhausted','search_exhausted'].includes(optimizationResult.stop_reason??'')&&<button type="button" disabled={busy} onClick={()=>{setParentRun(run.id);setPreset('building_holdout');setQuestion('Evaluate the locked calibrated candidate on geographically separate holdout data.');setModelIds((run.context.models as {id:string}[]).map(m=>m.id));setMemory(String(run.context.memory_mb));setImage('');setReference('');setReferenceConfirmed(false);setHoldoutConfirmed(false);setInputTab('sources');setOpen(true);invalidate();}}>Prepare geographic holdout</button>}</>}
    </section>}
    {resultTab==='overview'&&hasHoldout&&<section aria-label="Geographic holdout" className="research-step"><strong>Locked geographic holdout</strong><p>One approved evaluation; no retuning.</p>{terminal(run.status)&&!holdoutResult&&!decisionError&&<p>Verifying holdout evidence…</p>}{decisionError&&<><p role="alert">{decisionError}</p><button type="button" onClick={()=>setDecisionRefresh(v=>v+1)}>Reload holdout evidence</button></>}{holdoutResult&&<><p>{holdoutResult.status.replaceAll('_',' ')}</p>{holdoutResult.reason&&<p>{holdoutResult.reason}</p>}<dl>{['precision','recall','f1'].map(k=><div key={k}><dt>{k}</dt><dd>{holdoutResult.calibration_metrics[k].toFixed(4)} → {holdoutResult.candidate[k as 'precision'|'recall'|'f1']?.toFixed(4)??'unavailable'}</dd></div>)}</dl>{holdoutResult.candidate.size_strata?.map(g=><p key={g.size}>{g.size.replaceAll('_',' ')}: {g.matched}/{g.references}</p>)}<p>{holdoutResult.qualification}</p></>}</section>}
    {resultTab==='overview'&&hasDecisions&&<section aria-label="Research decisions" className="research-step">
      <strong>Research decisions</strong>
      {!terminal(run.status)&&<p>Criteria are fixed at approval. Awaiting verified results.</p>}
      {terminal(run.status)&&!decisions&&!decisionError&&<p>Verifying decision evidence…</p>}
      {decisionError&&<><p role="alert">{decisionError}</p><button type="button" onClick={()=>setDecisionRefresh(v=>v+1)}>Reload decisions</button></>}
      {decisions&&<><p>{decisions.qualification}</p>{decisions.hypotheses.map(h=><div key={h.id} className="research-step"><strong>{h.statement}</strong><p>{h.status.replaceAll('_',' ')}</p>{h.criteria.map((c,i)=><p key={i}>{c.step}.{c.metric} {c.operator} {c.threshold} · observed {c.observed??'unavailable'} · {c.status.replaceAll('_',' ')}</p>)}</div>)}
      {decisions.model_selection&&<div className="research-step"><strong>Reference-based model comparison</strong><p>{decisions.model_selection.status.replaceAll('_',' ')}</p><p>Preferred: {decisions.model_selection.preferred_steps.join(', ')||'None'}</p>{decisions.model_selection.reasons?.map((reason,i)=><p key={i}>{reason}</p>)}{decisions.model_selection.candidates.map(c=><div key={c.step} className="research-step"><strong>{c.step} · {c.status.replaceAll('_',' ')}</strong><dl>{Object.entries({F1:c.f1,Precision:c.precision,Recall:c.recall,References:c.references,Predictions:c.predictions,'Valid image fraction':c.valid_fraction,'Rank score':c.rank_score}).filter(([,v])=>v!==undefined).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{Number(v).toLocaleString(undefined,{maximumFractionDigits:4})}</dd></div>)}</dl>{c.reason&&<p>{c.reason}</p>}{c.precision_interval&&<p>Precision Wilson interval: {c.precision_interval.map(v=>v.toFixed(4)).join(' – ')}</p>}{c.recall_interval&&<p>Recall Wilson interval: {c.recall_interval.map(v=>v.toFixed(4)).join(' – ')}</p>}{c.size_strata&&<details><summary>Reference recall by size</summary>{c.size_strata.map(s=><p key={s.size}>{s.size.replaceAll('_',' ')}: {s.matched}/{s.references} · {s.recall===null?'unavailable':(100*s.recall).toFixed(1)+'%'}</p>)}</details>}</div>)}{Boolean(decisions.model_selection.paired_recall?.length)&&<details><summary>Paired recall comparisons</summary>{decisions.model_selection.paired_recall?.map(s=><div key={s.a+':'+s.b} className="research-step"><strong>{s.a} vs {s.b}</strong><p>Exclusive matches: {s.a_only} / {s.b_only}</p><p>Recall difference (B − A): {(100*s.recall_difference_b_minus_a).toFixed(2)} pp</p><p>Exact p: {s.p_exact.toPrecision(4)} · Holm p: {s.p_holm.toPrecision(4)}</p></div>)}</details>}{decisions.model_selection.spatial_block_recall&&<details><summary>Spatial block recall sensitivity</summary>{decisions.model_selection.spatial_block_recall.comparisons.map(s=><div key={s.a+':'+s.b+':'+s.scale_m} className="research-step"><strong>{s.a} vs {s.b} · {s.scale_m} m</strong><p>{s.blocks} occupied blocks · {s.informative_blocks} informative · {s.status}</p>{s.reason&&<p>{s.reason}</p>}{s.p_block_exact!==undefined&&<p>Block exact p: {s.p_block_exact.toPrecision(4)} · Holm p: {s.p_block_holm?.toPrecision(4)}</p>}</div>)}<p>{decisions.model_selection.spatial_block_recall.qualification}</p></details>}<p>{decisions.model_selection.scope}</p></div>}</>}
    </section>}
    {resultTab==='overview'&&<div className="research-step-list">{run.plan.steps.map(s=>{const node=run.steps[s.id];return <div key={s.id} className="research-step" data-step-status={node.status}>
      <strong>{s.id} · {node.status}</strong><small>{s.tool.replaceAll('_',' ')} · attempt {node.attempt}</small>
      {node.reason&&<p>{node.reason}</p>}{node.condition&&<small>Condition: {node.condition.metric} = {node.condition.observed} ({node.condition.decision?'true':'false'})</small>}
      {node.error&&<p role="alert">{node.error}</p>}
      {node.status==='completed'&&<button type="button" onClick={()=>{setSelectedStep(s.id);setResultTab('evidence');}}>Review {s.id}</button>}
      {node.status==='completed'&&['spatial_select','building_extraction','spectral_index','spectral_change','network_topology'].includes(s.tool)&&<button type="button" disabled={busy} onClick={()=>void previewStep(node.job_id)}>Preview {s.id} on map</button>}
    </div>;})}</div>}
    {resultTab==='evidence'&&<><label>Scientific step<select aria-label="Research evidence step" value={selectedStep} onChange={e=>setSelectedStep(e.target.value)}><option value="">Select completed step</option>{run.plan.steps.filter(s=>run.steps[s.id].status==='completed').map(s=><option value={s.id} key={s.id}>{s.id}</option>)}</select></label>
      {selectedStep&&run.steps[selectedStep]?.status==='completed'&&<div className="research-step"><dl>{Object.entries(run.steps[selectedStep].metrics??{}).map(([k,v])=><div key={k}><dt>{k.replaceAll('_',' ')}</dt><dd>{Number(v).toLocaleString(undefined,{maximumFractionDigits:4})}</dd></div>)}</dl>{run.steps[selectedStep].limitations?.map((x,i)=><p key={i}>{x}</p>)}{p.projectId&&token&&<ResearchEvidenceView key={run.id+selectedStep} projectId={p.projectId} token={token} runId={run.id} stepId={selectedStep} onMap={p.onResearchMap}/>}<button type="button" disabled={busy} onClick={()=>void perform(async()=>{const evidence=await getGISJob(p.projectId!,run.steps[selectedStep].job_id);if(alive.current)saveJson(evidence,'research-step-'+selectedStep+'.json');})}>Download {selectedStep} evidence</button>{run.steps[selectedStep].artifacts?.map(a=><button type="button" key={a} disabled={busy} onClick={()=>void perform(()=>downloadBuildingArtifact(p.projectId!,run.steps[selectedStep].job_id,a))}>Download {a}</button>)}</div>}</>}
    {resultTab==='evidence'&&terminal(run.status)&&<div className="research-step">
       <button type="button" aria-expanded={showReview} onClick={()=>setShowReview(v=>!v)}>AI evidence review</button>
       {showReview&&<><label>Review question<textarea aria-label="Research review question" value={reviewQuestion} maxLength={2000} onChange={e=>{setReviewQuestion(e.target.value);setReview(null);}}/></label>
       <p>The selected language model receives verified metric values and step labels, not coordinates or source files. The server supplies all displayed numbers.</p>
       <button type="button" disabled={busy||reviewQuestion.trim().length<2||!token} onClick={()=>void perform(async()=>{const v=await reviewResearch(p.projectId!,token,run.id,reviewQuestion.trim(),p.modelId);if(alive.current)setReview(v);})}>Analyze evidence</button>
       {review&&<><p>{review.qualification}</p>{review.facts.map(f=><div key={f.step+':'+f.metric}><strong>{f.metric.replaceAll('_',' ')}: {f.value.toLocaleString(undefined,{maximumFractionDigits:6})}</strong><p>{f.step} · {f.accuracy_validation}</p><button type="button" onClick={()=>setSelectedStep(f.step)}>Inspect {f.step}</button>{f.limitations.map((l,i)=><p key={i}>{l}</p>)}</div>)}
       {review.limitations.filter(l=>l.status!=='completed').map(l=><p key={l.step}>{l.step}: {l.status}</p>)}
       {review.comparisons?.map(c=><div key={c.a+':'+c.b+':'+c.metric}><strong>{c.metric.replaceAll('_',' ')} · {c.b} minus {c.a}: {c.difference_b_minus_a.toLocaleString(undefined,{maximumFractionDigits:6})}</strong><p>{c.qualification}</p></div>)}
       {review.markdown&&<button type="button" onClick={()=>{const href=URL.createObjectURL(new Blob([review.markdown!],{type:'text/markdown'}));const a=document.createElement('a');a.href=href;a.download='scientific-interpretation.md';document.body.appendChild(a);a.click();a.remove();window.setTimeout(()=>URL.revokeObjectURL(href),1000);}}>Download scientific interpretation</button>}
       {review.suggested_questions.map((q,i)=><button key={i} type="button" onClick={()=>{setParentRun(run.id);setQuestion(q);setPreset('');setInputTab('question');setOpen(true);invalidate();}}>Investigate: {q}</button>)}
       <button type="button" onClick={()=>saveJson(review,'research-review-'+run.id+'.json')}>Download AI evidence review</button></>}
       </>}
    </div>}
    {resultTab==='exports'&&<div className="research-export">{run.status==='completed'&&p.projectId&&token&&(Boolean(run.plan.figures?.length)||(run.plan.figure_policy==='all_steps'||run.plan.figure_policy==='professional'))&&<ResearchFigureGallery key={run.id} projectId={p.projectId} token={token} runId={run.id}/>}
    {run.status==='completed'&&p.projectId&&token&&<MissionResults key={'mission-audit-'+run.id} projectId={p.projectId} token={token} runId={run.id} modelId={p.modelId} question={String(run.context.question??'')}/>}
    {run.status==='completed'&&p.projectId&&token&&<ResearchEvidenceFigures key={'evidence-figures-'+run.id} projectId={p.projectId} token={token} runId={run.id} modelId={p.modelId} question={question.trim()||'Choose scientifically informative spatial figures from the verified results.'}/>}
    {run.status==='completed'&&p.projectId&&token&&<ResearchFigureLibrary key={'library-'+run.id} projectId={p.projectId} token={token} runId={run.id} steps={run.plan.steps.filter(s=>run.steps[s.id]?.status==='completed')}/>}<p>Verified results and source identities, with explicit scientific limitations.</p><button type="button" disabled={busy} onClick={()=>void perform(async()=>{const report=await researchReport(p.projectId!,token,run.id);if(alive.current)saveJson(report,'research-'+run.id+'.json');})}>Download research report</button><button type="button" disabled={busy} onClick={()=>void perform(()=>downloadResearchReport(p.projectId!,token,run.id,'markdown'))}>Download Markdown report</button><button type="button" disabled={busy} onClick={()=>void perform(()=>downloadResearchReport(p.projectId!,token,run.id,'csv'))}>Download scientific metrics CSV</button><button type="button" disabled={busy} onClick={()=>void perform(()=>downloadResearchReport(p.projectId!,token,run.id,'zip'))}>Download reproducibility bundle</button>{(Boolean(run.plan.figures?.length)||(run.plan.figure_policy==='all_steps'||run.plan.figure_policy==='professional'))&&<p>The completed bundle includes the illustrated Markdown report, PNG and SVG figures, data receipts and checksums.</p>}</div>}
    {!terminal(run.status)&&<><button type="button" disabled={busy} onClick={()=>void perform(async()=>{const value=await researchAction(p.projectId!,token,run.id,'cancel');if(alive.current){setRun(value);setPaused(false);}})}>Cancel research</button>{paused&&<button type="button" disabled={busy} onClick={()=>{setError('');setPaused(false);}}>Resume monitoring</button>}</>}
    {run.status==='failed'&&run.plan.optimization&&<p>Trial budget is sealed. Review the evidence and approve a new campaign instead of retrying.</p>}
    {run.status==='failed'&&run.plan.holdout&&<p>Holdout is a one-shot evaluation; retry is not permitted.</p>}
    {run.status==='failed'&&receipt&&<p>Revision checkpoints are immutable. Use a new approved revision rather than retrying.</p>}
    {run.status==='failed'&&!run.plan.optimization&&!run.plan.holdout&&!receipt&&<button type="button" disabled={busy} onClick={()=>void perform(async()=>{const value=await researchAction(p.projectId!,token,run.id,'retry');if(alive.current){setRun(value);setPaused(false);}})}>Retry failed steps</button>}
    {error&&<p role="alert">{error}</p>}
 </section>;
 function previewStep(jobId:string){return perform(async()=>{const job=await getGISJob(p.projectId!,jobId);const data=job.result as {features?:GeoJSON.Feature[];results?:{geometry:GeoJSON.Geometry}[]};if(alive.current)p.onPreview((data.features??data.results??[]).map(f=>f.geometry).filter((g):g is GeoJSON.Geometry=>Boolean(g)));});}
 return <><details className="professional-panel research-agent" open={open} onToggle={e=>setOpen(e.currentTarget.open)}>
   <summary>Research Agent</summary>
   <section aria-label="Research agent" className="professional-form">
    <p className="research-description">Approve a scientific plan; the server continues executing after the browser closes.</p>
    <label>Operator token<input aria-label="Research operator token" type="password" autoComplete="off" value={token} onChange={e=>{setToken(e.target.value);setPaused(true);}}/></label>
    <div className="research-tabs" role="group" aria-label="Research input view">{(['question','sources','history'] as const).map(t=><button type="button" key={t} aria-pressed={inputTab===t} onClick={()=>setInputTab(t)}>{t==='question'?'Plan':t==='sources'?'Sources':'History'}</button>)}</div>
    <div className="research-input-page" hidden={inputTab!=='question'}>
    {parentRun&&<div className="research-step"><strong>{preset==='building_holdout'?'Locked geographic holdout':'Follow-up research'}</strong><p>{preset==='building_holdout'?'Select a new disjoint map area, different imagery and separate reference layer. The calibrated parameters are locked.':'Uses verified metrics from the selected historical run. Current input sources still require confirmation.'}</p><button type="button" onClick={()=>{setParentRun(null);setPreset('');setHoldoutConfirmed(false);invalidate();}}>Start independent research</button></div>}
    <label>Research question<textarea aria-label="Research question" rows={3} maxLength={2000} value={question} onChange={e=>{setQuestion(e.target.value);invalidate();}}/></label>
    {!parentRun&&p.projectId&&token&&<ResearchMission key={p.projectId+':'+token+':'+p.modelId+':'+question+':'+areaKey} projectId={p.projectId} token={token} modelId={p.modelId} question={question} getContext={context} hasArea={Boolean(validArea)} disabled={busy} onPreview={p.onPreview} onRun={value=>{setRun(value);setPaused(false);setResultTab('overview');setSelectedStep('');}}/>}
    {!parentRun&&<section className="research-step" aria-label="Guided workflow recommendation">
      <label>Workflow recommendation engine<select aria-label="Workflow recommendation engine" value={intentMode} onChange={e=>{setIntentMode(e.target.value as 'provider'|'offline');setIntent(null);invalidate();}}><option value="provider">Configured language model</option><option value="offline">Offline catalog matching</option></select></label>
      <button type="button" disabled={!ready} onClick={()=>void perform(async()=>{const generation=revision.current;const value=await recommendResearchWorkflow(p.projectId!,token,question.trim(),context(),p.modelId,intentMode);if(alive.current&&generation===revision.current)setIntent(value);})}>Recommend workflow</button>
      <p>{intentMode==='offline'?'Local bilingual rules match a catalog scope; this is not language-model reasoning.':'AI selects a bounded workflow.'} Review its scope and input requirements before creating a plan.</p>
      {intent?.status==='clarification'&&<p>{intent.clarification}</p>}
      {intent?.status==='unsupported'&&<p>No guided workflow covers this request. Refine the question or use advanced planning; unsupported conclusions are not guaranteed.</p>}
      {intent?.readiness&&<><strong>{intent.readiness.title}</strong><p>{intent.readiness.scope}</p><p>{intent.readiness.step_count} analysis steps · {intent.readiness.status.replaceAll('_',' ')}</p>
       {intent.readiness.missing.map(m=><p key={m.key}>{m.instruction}</p>)}{intent.readiness.diagnostic&&<p>{intent.readiness.diagnostic}</p>}
       <button type="button" onClick={()=>{const selected=intent.readiness!;setPreset(selected.task);invalidate();setReadiness(selected);if(selected.status!=='ready_for_review')setInputTab('sources');}}>Use recommended workflow</button>
       <p>{intent.readiness.qualification}</p></>}
    </section>}
    <label>Planning<select aria-label="Research planning mode" value={preset} onChange={e=>{setPreset(e.target.value as ResearchPreset|'');if(e.target.value!=='building_holdout')setParentRun(null);setHoldoutConfirmed(false);invalidate();}}>
      <option value="">Advanced: selected language model</option>
      <optgroup label="General GIS and spatial science"><option value="vector_review">Project vector review</option><option value="site_assessment">Site assessment (DEM)</option><option value="raster_spatial">Spatial statistics</option><option value="network_review">Network topology review</option></optgroup>
      <optgroup label="Terrain and hydrology"><option value="terrain_research">Terrain sensitivity and Moran I</option><option value="hydrology_research">Terrain and hydrology research</option><option value="natural_uncertainty">Terrain and drainage uncertainty</option><option value="drainage_screening">Drainage-relative terrain screening</option></optgroup>
      <optgroup label="Remote sensing and ecology"><option value="change_detection">Spectral change study</option><option value="optical_ecology">Calibrated optical ecology</option><option value="landscape_research">Landscape and land cover change</option><option value="terrain_ecology">Terrain–optical ecology association</option><option value="natural_site_diagnosis">Integrated natural landscape diagnosis</option><option value="landcover_model">Spatially validated land-cover classifier</option></optgroup>
      <optgroup label="Time and three-dimensional science"><option value="raster_temporal">Multi-date raster trends</option><option value="lidar_research">Point cloud research</option></optgroup>
      <optgroup label="Building research"><option value="building_inventory">Building candidate inventory</option><option value="building_optimization">Adaptive building calibration</option>{parentRun&&preset==='building_holdout'&&<option value="building_holdout">Locked geographic holdout</option>}</optgroup>
    </select></label>
    {!parentRun&&<ResearchStormScenario key={String(p.projectId)+':storm:'+token} disabled={busy||!p.projectId||!token||!validArea} onInvalidate={invalidate} onPrepare={plan=>void perform(async()=>{
      const input={question:'Assess the selected region under an explicitly specified closed-domain storm scenario.',context:context()};setQuestion(input.question);invalidate();setPreset('');const generation=revision.current;
      const value=await assessResearchDesign(p.projectId!,token,input.question,input.context,plan,true);
      if(alive.current&&revision.current===generation){setDesign(value);setDesignGeneration(generation);if(value.proposal){approvalRequest.current=crypto.randomUUID();setApprovedInput(input);setProposal(value.proposal);}}
    })}/>}
    {!parentRun&&!preset&&<section className="research-step" aria-label="Scientific design preview">
      <button type="button" disabled={!ready} onClick={()=>void perform(async()=>{
        const generation=revision.current;const input={question:question.trim(),context:context()};
        const value=await designResearch(p.projectId!,token,input.question,input.context,p.modelId);
        if(alive.current&&revision.current===generation){setDesign(value);setDesignGeneration(generation);}
      })}>Design scientific workflow</button>
      <p>Design the study independently of available data, then inspect required inputs. No jobs are created.</p>
      <fieldset><legend>Controlled scientific experiment</legend>
        <label>Experiment protocol<select value={experiment} onChange={e=>setExperiment(e.target.value as ResearchExperimentFamily)} disabled={busy}>
          <option value="routing">Hydrology routing methods</option>
          <option value="connectivity">Landscape connectivity</option>
          <option value="vegetation_threshold">NDVI threshold sensitivity</option>
          <option value="spatial_neighborhood">Spatial neighborhood sensitivity</option>
        </select></label>
        <button type="button" disabled={!ready} onClick={()=>void perform(async()=>{
          const generation=revision.current;const input={question:question.trim(),context:context()};
          const value=await prepareResearchExperiment(p.projectId!,token,input.question,input.context,experiment);
          if(alive.current&&revision.current===generation){
            setDesign(value);setDesignGeneration(generation);setProposal(null);setApprovedInput(null);approvalRequest.current=null;
            if(value.proposal){approvalRequest.current=crypto.randomUUID();setApprovedInput(input);setProposal(value.proposal);}
          }
        })}>Prepare controlled experiment</button>
        <p>Fixed reference and candidate methods, identical inputs, explicit approval. Comparisons are descriptive sensitivity, not accuracy claims.</p>
      </fieldset>
      <fieldset><legend>Full factorial experiment</legend>
        <label>Factorial protocol<select value={factorial} onChange={e=>setFactorial(e.target.value as ResearchFactorialFamily)} disabled={busy}>
          <option value="runoff_factorial">Rainfall × curve number</option>
          <option value="routing_factorial">Routing × conditioning</option>
          <option value="savi_factorial">SAVI soil L × threshold</option>
        </select></label>
        <p>Four required jobs, two factors, no partial designs or automatic execution.</p>
        <button type="button" disabled={!ready} onClick={()=>void perform(async()=>{
          const generation=revision.current;const input={question:question.trim(),context:context()};
          const value=await prepareResearchFactorial(p.projectId!,token,input.question,input.context,factorial,4);
          if(alive.current&&revision.current===generation){
            setDesign(value);setDesignGeneration(generation);setProposal(null);setApprovedInput(null);approvalRequest.current=null;
            if(value.proposal){approvalRequest.current=crypto.randomUUID();setApprovedInput(input);setProposal(value.proposal);}
          }
        })}>Prepare factorial experiment</button>
      </fieldset>
      {design?.status==='unsupported'&&<p>No supported scientific design was proposed.</p>}
      {design?.status==='clarification'&&<p>{design.clarification}</p>}
      {design?.plan&&design.assessment&&<>
        <strong>{design.plan.title}</strong>
        <p>{designGeneration===revision.current?design.assessment.status.replaceAll('_',' '):'Inputs changed; reassessment required.'}</p>
        <ol>{design.plan.steps.map(s=><li key={s.id}>{s.id} · {s.tool.replaceAll('_',' ')}</li>)}</ol>
        <p>Dependency waves: {design.assessment.dependency_layers.map(layer=>layer.join(', ')).join(' → ')}</p>
        {design.assessment.requirements.map(r=><p key={r.key}>{r.key.replaceAll('_',' ')} · {r.status} · {r.steps.join(', ')}{r.catalog_hints.length>0?' · catalog hints: '+r.catalog_hints.join(', '):''}</p>)}
        {design.assessment.conflicts.map(c=><p key={c}>{c}</p>)}
        {design.assessment.diagnostic&&<p>{design.assessment.diagnostic}</p>}
        <p>{design.assessment.qualification}</p>
        {p.projectId&&token&&design.assessment.status==='needs_inputs'&&<ResearchSourcePreparation
          key={(design.design_sha256??design.plan.title)+":"+revision.current} projectId={p.projectId} token={token} question={question.trim()} plan={design.plan}
          getContext={context} disabled={busy} onPrepared={async(value,input)=>{
            if(!alive.current||question.trim()!==input.question||JSON.stringify(context())!==JSON.stringify(input.context))return;
            const generation=revision.current;const c=value.context;const availableAssets=await listImagery();if(!alive.current||revision.current!==generation)return;setAssets(availableAssets);
            if(c.image_id&&c.image_id!==image){
              if(c.optical_config)preparedOptical.current={image:c.image_id,config:c.optical_config};
              if(c.raster_config)preparedRaster.current=c.raster_config;
              setImage(c.image_id);
            }
            if(c.after_image_id&&c.after_image_id!==after)setAfter(c.after_image_id);
            if(c.model_ids.length)setModelIds(c.model_ids);
            if(c.cloud_id||c.reference_cloud_id){const available=await listResearchClouds(p.projectId!,token);if(!alive.current||revision.current!==generation)return;setClouds(available);setCloud(c.cloud_id??'');setReferenceCloud(c.reference_cloud_id??'');}
            if(c.dem_id&&c.dem_id!==dem){setDem(c.dem_id);setMeter(c.dem_meters_confirmed);}
            invalidate();setInputTab('sources');
          }}/>}
        <button type="button" disabled={busy} onClick={()=>setInputTab('sources')}>Configure required inputs</button>
        <button type="button" disabled={!ready} onClick={()=>void perform(async()=>{
          if(!design.plan)return;
          const input={question:question.trim(),context:context()};const generation=revision.current;
          const value=await assessResearchDesign(p.projectId!,token,input.question,input.context,design.plan,true);
          if(alive.current&&revision.current===generation){
            setDesign(value);setDesignGeneration(generation);setProposal(null);setApprovedInput(null);approvalRequest.current=null;
            if(value.proposal){approvalRequest.current=crypto.randomUUID();setApprovedInput(input);setProposal(value.proposal);}
          }
        })}>Recheck and prepare this design</button>
      </>}
    </section>}
    {!parentRun&&<GuidedParameters task={preset} values={parameterValues} onChange={value=>{setParameterValues(value);invalidate();}}/>}
    {preset&&guidedTasks.includes(preset)&&<section aria-label="Workflow source readiness" className="research-step">
      <button type="button" disabled={!ready||!validOptions(preset,parameterValues)} onClick={()=>void perform(async()=>{const generation=revision.current;const value=await checkResearchReadiness(p.projectId!,token,preset,context(),numericOptions(preset,parameterValues));if(alive.current&&generation===revision.current)setReadiness(value);})}>Check selected inputs</button>
      {readiness&&<><p>{readiness.status.replaceAll('_',' ')}</p>{readiness.missing.map(m=><p key={m.key}>{m.instruction}</p>)}{readiness.diagnostic&&<p role="alert">{readiness.diagnostic}</p>}
       {readiness.native_grids?.map(g=><p key={g.step}>{g.step}: {g.shape[1]} × {g.shape[0]} · {g.resolution_m.join(' × ')} m · {g.window_pixels.toLocaleString()} / {g.pixel_budget.toLocaleString()} cells · {g.crs}</p>)}
       {readiness.adaptive_advice?.map(advice=><section key={advice.kind}><strong>Adaptive parameter advice</strong><p>{advice.message}</p>{advice.candidates.map(candidate=><div key={JSON.stringify(candidate.options)}><p>{Object.entries(candidate.options).map(([k,v])=>k.replaceAll('_',' ')+': '+v).join(' · ')}{candidate.block_size_m&&' · '+candidate.block_size_m.join(' × ')+' m'}{candidate.minimum_training_cells!==undefined&&' · minimum potential training cells: '+candidate.minimum_training_cells}{candidate.contributing_area_m2!==undefined&&' · '+candidate.contributing_area_m2.toLocaleString()+' m²'}{candidate.ensemble_cell_steps!==undefined&&' · '+candidate.ensemble_cell_steps.toLocaleString()+' cell-steps'}</p><button type="button" onClick={()=>{setParameterValues(old=>({...old,...Object.fromEntries(Object.entries(candidate.options).map(([k,v])=>[k,String(v)]))}));invalidate();}}>Use candidate parameters</button></div>)}</section>)}
       <p>{readiness.qualification}</p></>}
    </section>}
    <p>{validArea?'Selected polygon will be frozen at planning.':'Select a polygon study area on the map.'}</p>
    </div><div className="research-input-page" hidden={inputTab!=='sources'}>
    <ResearchTrustedSources key={String(p.projectId)+':trusted:'+token} projectId={p.projectId} token={token} disabled={busy} assets={assets} clouds={clouds} onCloudCreated={cloud=>setClouds(old=>[...old.filter(c=>c.id!==cloud.id),cloud])} onCreated={asset=>setAssets(old=>[...old.filter(a=>a.id!==asset.id),asset])}/>
    <ResearchElevationSource key={String(p.projectId)+':elevation:'+token} projectId={p.projectId} token={token} assets={assets} disabled={busy} onCreated={asset=>setAssets(old=>[...old.filter(a=>a.id!==asset.id),asset])}/>
    <ResearchFusionPreparation key={String(p.projectId)+':preparation:'+token} projectId={p.projectId} token={token} assets={assets} disabled={busy} onCreated={asset=>setAssets(old=>[...old.filter(a=>a.id!==asset.id),asset])}/>
    <ResearchFusionCube key={String(p.projectId)+':fusion:'+token} projectId={p.projectId} token={token} assets={assets} disabled={busy} onCreated={asset=>setAssets(old=>[...old.filter(a=>a.id!==asset.id),asset])}/>
    <ResearchDataAcquisition key={String(p.projectId)+':'+token} projectId={p.projectId} token={token} assets={assets} disabled={busy} onCreated={asset=>setAssets(old=>[...old.filter(a=>a.id!==asset.id),asset])}/>
    <ResearchNativeOpticalStack key={String(p.projectId)+':'+token} projectId={p.projectId} token={token} assets={assets} disabled={busy} onCreated={asset=>setAssets(old=>[...old.filter(a=>a.id!==asset.id),asset])}/>
    <ResearchAlignment key={String(p.projectId)+':'+token} projectId={p.projectId} token={token} assets={assets} disabled={busy} onCreated={asset=>setAssets(old=>[...old.filter(a=>a.id!==asset.id),asset])}/>
    <label>Image<select aria-label="Research image" value={image} onChange={e=>{setImage(e.target.value);invalidate();}}>
      <option value="">None</option>{assets.map(a=><option key={a.id} value={a.id}>{a.name}</option>)}
    </select></label>
    <label>DEM<select aria-label="Research DEM" value={dem} onChange={e=>{setDem(e.target.value);setMeter(false);invalidate();}}>
      <option value="">None</option>{assets.filter(a=>a.bands===1).map(a=><option key={a.id} value={a.id}>{a.name}</option>)}
    </select></label>
    <label className="gis-check"><input type="checkbox" checked={meter} onChange={e=>{setMeter(e.target.checked);invalidate();}}/> Confirm DEM elevations in meters</label>
    <label>After / label image<select aria-label="Research after image" value={after} onChange={e=>{setAfter(e.target.value);invalidate();}}>
      <option value="">None</option>{assets.filter(a=>a.id!==image).map(a=><option key={a.id} value={a.id}>{a.name}</option>)}
    </select></label>
    <label className="gis-check"><input type="checkbox" checked={spectral} onChange={e=>{setSpectral(e.target.checked);invalidate();}}/> Confirm spectral bands and full-image scope</label>
    {spectral&&<><label>Index<select value={index} onChange={e=>{setIndex(e.target.value as 'ndvi'|'ndwi');invalidate();}}><option value="ndvi">NDVI</option><option value="ndwi">NDWI</option></select></label>
      <label>First band<input type="number" min={1} max={64} value={first} onChange={e=>{setFirst(e.target.value);invalidate();}}/></label>
      <label>Second band<input type="number" min={1} max={64} value={second} onChange={e=>{setSecond(e.target.value);invalidate();}}/></label></>}
    <label className="gis-check"><input type="checkbox" checked={opticalConfirmed} onChange={e=>{setOpticalConfirmed(e.target.checked);invalidate();}}/> Confirm calibrated reflectance and optical band roles (both dates if used)</label>
    {opticalConfirmed&&<fieldset><legend>Optical ecology inputs</legend>{['blue','green','red','nir','swir1','swir2','rededge'].map(role=><label key={role}>{role.toUpperCase()} band<input type="number" min={1} max={64} value={opticalBands[role]??''} onChange={e=>{setOpticalBands(old=>({...old,[role]:e.target.value}));invalidate();}}/></label>)}
      <label>QA band (optional)<input type="number" min={1} max={64} value={qaBand} onChange={e=>{setQaBand(e.target.value);setClearAttested(false);invalidate();}}/></label>
      {qaBand?<label>QA scheme<select value={qaScheme} onChange={e=>{setQaScheme(e.target.value as typeof qaScheme);invalidate();}}><option value="binary">Binary clear mask</option><option value="sentinel_clear">Sentinel SCL clear</option><option value="landsat_clear">Landsat QA_PIXEL clear</option></select></label>:<label className="gis-check"><input type="checkbox" checked={clearAttested} onChange={e=>{setClearAttested(e.target.checked);invalidate();}}/> Attest imagery is already quality-screened (no independent cloud QA)</label>}</fieldset>}
    <label className="gis-check"><input type="checkbox" checked={rasterConfirmed} onChange={e=>{setRasterConfirmed(e.target.checked);invalidate();}}/> Confirm native raster band semantics, units and aligned class codes or dates</label>
    {rasterConfirmed&&<fieldset><legend>Native raster science</legend><label>Data mode<select value={rasterMode} onChange={e=>{setRasterMode(e.target.value as typeof rasterMode);invalidate();}}><option value="categorical">Categorical labels</option><option value="continuous">Continuous physical variables</option><option value="timeseries">Dated bands (same variable and unit)</option><option value="multiband">Ordered physical bands (SAR, hyperspectral, fusion, geostatistics)</option></select></label>
      <label>Band numbers (comma separated)<input value={rasterBands} onChange={e=>{setRasterBands(e.target.value);invalidate();}}/></label><label>Physical unit or class code convention<input value={rasterUnit} onChange={e=>{setRasterUnit(e.target.value);invalidate();}}/></label>
      {rasterMode==='multiband'&&<><p>Confirm band order for the requested scientific method: SAR master real/imaginary, slave real/imaginary; fusion A, B, SD A, SD B; kriging target, observations; regression response then predictors; distributed runoff rainfall mm then curve number.</p><label>Wavelengths in nm (hyperspectral only)<input value={wavelengths} onChange={e=>{setWavelengths(e.target.value);invalidate();}}/></label></>}
      {rasterMode==='timeseries'&&<label>Acquisition days (comma separated, increasing)<input value={rasterTimes} onChange={e=>{setRasterTimes(e.target.value);invalidate();}}/></label>}</fieldset>}
    <fieldset><legend>Project point clouds</legend>
      <label>Source cloud<select value={cloud} onChange={e=>{setCloud(e.target.value);invalidate();}}><option value="">None</option>{clouds.map(c=><option key={c.id} value={c.id}>{c.name} · {c.points} points</option>)}</select></label>
      <label>Reference / ground cloud<select value={referenceCloud} onChange={e=>{setReferenceCloud(e.target.value);invalidate();}}><option value="">None</option>{clouds.filter(c=>c.id!==cloud).map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
      <label>Cloud file<input type="file" accept=".csv,.las,.laz" onChange={e=>setCloudFile(e.target.files?.[0]??null)}/></label>
      <label>Projected metre EPSG<input type="number" min={1} value={cloudEpsg} onChange={e=>setCloudEpsg(e.target.value)}/></label>
      <label>Declared vertical datum (metres)<input value={cloudDatum} onChange={e=>setCloudDatum(e.target.value)}/></label>
      <button type="button" disabled={busy||!p.projectId||!token||!cloudFile||!cloudEpsg||!cloudDatum.trim()} onClick={()=>void perform(async()=>{if(!p.projectId||!cloudFile)return;const item=await uploadResearchCloud(p.projectId,token,cloudFile,Number(cloudEpsg),cloudDatum.trim());setClouds(old=>[...old,item]);setCloud(item.id);setCloudFile(null);invalidate();})}>Upload approved cloud</button>
      <p>Research library: small XYZ/ICP up to 16 MiB and 100,000 points; LAS/LAZ streaming up to 128 MiB and 10 million points, subject to work budgets. Paired studies require the same declared CRS and datum.</p></fieldset>
    <label>Reference layer<select aria-label="Research reference layer ID" value={reference} onChange={e=>{setReference(e.target.value);setReferenceConfirmed(false);invalidate();}}><option value="">None</option>{p.layers.map(l=><option key={l.id} value={l.id}>{l.name}</option>)}</select></label>
    {reference&&<label className="gis-check"><input type="checkbox" checked={referenceConfirmed} onChange={e=>{setReferenceConfirmed(e.target.checked);invalidate();}}/> Confirm intended reference completeness</label>}
    {preset==='building_holdout'&&<label className="gis-check"><input type="checkbox" checked={holdoutConfirmed} onChange={e=>{setHoldoutConfirmed(e.target.checked);invalidate();}}/> Confirm holdout imagery and references were not used in training or calibration</label>}
    <label>Pre-noded network layer<select aria-label="Research network layer ID" value={network} onChange={e=>{setNetwork(e.target.value);setNetworkConfirmed(false);invalidate();}}><option value="">None</option>{p.layers.map(l=><option key={l.id} value={l.id}>{l.name}</option>)}</select></label>
    {network&&<label className="gis-check"><input type="checkbox" checked={networkConfirmed} onChange={e=>{setNetworkConfirmed(e.target.checked);invalidate();}}/> Confirm pre-noded edges and direction semantics (missing direction means both)</label>}
    <label>Raster memory budget (MiB)<select value={memory} onChange={e=>{setMemory(e.target.value);invalidate();}}>{[32,64,128,256,512].map(v=><option key={v} value={v}>{v}</option>)}</select></label>
    {models.length>0&&<fieldset><legend>Approved building models (selection order = preference)</legend>{models.map(m=><label key={m.id} className="gis-check"><input type="checkbox" checked={modelIds.includes(m.id)} disabled={modelIds.length>=4&&!modelIds.includes(m.id)} onChange={e=>{setModelIds(old=>e.target.checked?[...old,m.id]:old.filter(id=>id!==m.id));invalidate();}}/>{m.id}</label>)}{modelIds.length>0&&<p>Approved order: {modelIds.map((id,index)=>index+': '+id).join(' · ')}</p>}</fieldset>}
    </div><div className="research-input-page" hidden={inputTab!=='question'}>
    <button type="button" disabled={!ready||!validOptions(preset,parameterValues)} onClick={()=>void perform(async()=>{
      const input={question:question.trim(),context:context()};
      const generation=revision.current;
      const value=await proposeResearch(p.projectId!,token,input.question,input.context,p.modelId,preset||null,parentRun,numericOptions(preset,parameterValues));
      if(alive.current&&revision.current===generation){approvalRequest.current=crypto.randomUUID();setApprovedInput(input);setProposal(value);}
    })}>Propose research plan</button>
    {p.projectId&&token&&<ResearchFigureLibrary projectId={p.projectId} token={token} onRequest={kind=>{setQuestion(q=>q.trim()+'\nRequested scientific figure: '+kind.kind+'.');invalidate();}}/>}
    {proposal&&approvedInput&&<section aria-label="Proposed research plan">
      <h4>{proposal.plan.title}</h4>
      <p>Review the frozen input identities, parameters and prerequisites before approval.</p>
      {proposal.plan.intent_requirements&&<div className="research-step"><strong>Scientific requirement coverage</strong><p>Review the independently extracted or explicitly declared requirements before approval.</p><ol>{proposal.plan.intent_requirements.steps.map((r,i)=><li key={i}>{r.tool}{r.quote&&<span> · {r.quote}</span>}{Object.keys(r.params).length>0&&<pre>{JSON.stringify(r.params)}</pre>}{r.depends_on_tools.length>0&&<p>Required upstream: {r.depends_on_tools.join(", ")}</p>}{r.unconditional&&<p>Must execute unconditionally</p>}{r.gate&&<p>Required gate: {r.gate.source_tool}.{r.gate.metric} {r.gate.operator} {r.gate.threshold}</p>}</li>)}</ol>{!proposal.plan.intent_requirements.allow_additional_tools&&<p>No additional tool types permitted.</p>}{proposal.plan.intent_requirements.forbidden_tools.length>0&&<p>Excluded: {proposal.plan.intent_requirements.forbidden_tools.join(", ")}</p>}{proposal.plan.intent_requirements.figure_policy&&<p>Figure policy: {proposal.plan.intent_requirements.figure_policy}</p>}{proposal.plan.intent_requirements.required_figures.length>0&&<p>Required figures: {proposal.plan.intent_requirements.required_figures.join(", ")}</p>}</div>}
      <ol>{proposal.plan.steps.map(s=><li key={s.id}><strong>{s.id} · {s.tool}</strong><p>{s.depends_on.length?'After: '+s.depends_on.join(', '):'Independent root'}</p>{s.when&&<small>When {s.when.source_step}.{s.when.metric} {s.when.operator} {s.when.threshold}</small>}<pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{JSON.stringify(s.params,null,2)}</pre></li>)}</ol>
      {(proposal.plan.figure_policy==='all_steps'||proposal.plan.figure_policy==='professional')&&<div className="research-step"><strong>{proposal.plan.figure_policy==='professional'?'Professional scientific cartography':'Comprehensive scientific figures'}</strong><p>{proposal.plan.figure_policy==='professional'?'Prioritize verified thematic maps, spatial composites, 3D and temporal products; use scientific statistics when spatial evidence is unavailable.':'Render registered evidence-based figures for every applicable planned step.'}</p></div>}
      {Boolean(proposal.plan.figures?.length)&&<div className="research-step"><strong>Scientific figures (included in reproducibility bundle)</strong><ol>{proposal.plan.figures?.map((f,i)=><li key={i}>{f.kind.replaceAll('_',' ')} · {f.source_step}</li>)}</ol></div>}
      {Boolean(proposal.plan.hypotheses?.length)&&<div className="research-step"><strong>Preregistered criteria</strong>{proposal.plan.hypotheses?.map(h=><div key={h.id}><p>{h.statement}</p>{h.criteria.map((c,i)=><p key={i}>{c.step}.{c.metric} {c.operator} {c.threshold}</p>)}</div>)}</div>}
      {proposal.plan.model_selection&&<div className="research-step"><strong>Reference-based model comparison</strong><p>Validation steps: {proposal.plan.model_selection.validation_steps.join(', ')}</p><p>Minimum precision {proposal.plan.model_selection.minimum_precision}; recall {proposal.plan.model_selection.minimum_recall}; F1 {proposal.plan.model_selection.minimum_f1}; tie tolerance {proposal.plan.model_selection.tie_tolerance}.</p>{proposal.plan.model_selection.protocol&&<><p>Minimum references: {proposal.plan.model_selection.minimum_references}; predictions: {proposal.plan.model_selection.minimum_predictions}; valid image fraction: {proposal.plan.model_selection.minimum_valid_fraction}.</p><p>Confidence level: {proposal.plan.model_selection.confidence_level}; ranking: {proposal.plan.model_selection.ranking?.replaceAll('_',' ')}.</p></>}<p>Rank eligible candidates by the approved score on common support. No automatic promotion.</p></div>}
      {proposal.plan.optimization&&<div className="research-step"><strong>Approved optimization budget</strong><p>{proposal.plan.optimization.validation_steps.length} candidate pairs; at most {proposal.plan.optimization.max_trials} trials / {2*proposal.plan.optimization.max_trials} jobs.</p><p>Target F1 {proposal.plan.optimization.minimum_f1}; precision {proposal.plan.optimization.minimum_precision}; recall {proposal.plan.optimization.minimum_recall}.</p><p>Minimum gain {proposal.plan.optimization.minimum_gain}; patience {proposal.plan.optimization.patience}; minimum references {proposal.plan.optimization.minimum_references}; minimum predictions {proposal.plan.optimization.minimum_predictions}; valid image fraction {proposal.plan.optimization.minimum_valid_fraction}.</p>{proposal.plan.optimization.small_recall_target!==null&&<p>Small-building recall target {proposal.plan.optimization.small_recall_target}; minimum small references {proposal.plan.optimization.minimum_small_references}.</p>}<p>Model-pass budget: {proposal.plan.optimization.max_model_passes??2*proposal.plan.optimization.max_trials}. One per single route, two per ensemble; not GPU seconds.</p><p>Ranking: {proposal.plan.optimization.ranking}; confidence: {proposal.plan.optimization.confidence_level}; tie tolerance: {proposal.plan.optimization.tie_tolerance}. Prioritize reducing the largest objective deficit, then total deficit; model cost breaks otherwise equal decisions. Only the approved pairs may run. Calibration is not held-out validation.</p></div>}
      {proposal.plan.holdout&&<p>One evaluation using the locked calibration winner and unchanged criteria. No parameter search or retry. Review the new source manifest before approval.</p>}
      <details><summary>Frozen input manifest</summary><pre style={{maxHeight:220,overflow:'auto',whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{JSON.stringify(proposal.context,null,2)}</pre></details>
      <button type="button" disabled={busy||Boolean(run&&!terminal(run.status))} onClick={()=>void perform(async()=>{
        const value=await approveResearch(p.projectId!,token,approvedInput.question,approvedInput.context,proposal,approvalRequest.current??undefined);
        if(alive.current){setRun(value);setPaused(false);setResultTab('overview');setSelectedStep('');setParentRun(null);if(proposal.plan.holdout){setPreset('');setHoldoutConfirmed(false);}invalidate();}
      })}>Approve and execute research</button>
    </section>}
    </div><div className="research-input-page" hidden={inputTab!=='history'}>
    <button type="button" disabled={!p.projectId||!token||busy} onClick={()=>void perform(async()=>{const r=await researchRuns(p.projectId!,token);if(alive.current)setHistory(r.runs);})}>Load previous research runs</button>
    {history.length>0&&<label>Saved run<select aria-label="Saved research run" value={run?.id??''} onChange={e=>{const id=e.target.value;if(id)void perform(async()=>{const value=await researchRun(p.projectId!,token,id);if(alive.current){setRun(value);setPaused(false);}});}}>
      <option value="">Select run</option>{history.map(r=><option value={r.id} key={r.id}>{r.created_at} · {r.status}</option>)}</select></label>}
    </div>
    {error&&<p role="alert">{error}</p>}
   </section>
 </details>{p.active&&p.resultsTarget&&execution&&createPortal(execution,p.resultsTarget)}</>;
}
