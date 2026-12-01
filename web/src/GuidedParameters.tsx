import type {ResearchPreset} from './api';
type Field={key:string;label:string;initial:number;min:number;max:number;step:number};
const f=(key:string,label:string,initial:number,min:number,max:number,step:number):Field=>({key,label,initial,min,max,step});
const folds=[f('block_cells','Spatial block width (cells)',16,2,256,1),f('buffer_cells','Validation buffer (cells)',1,0,16,1)];
const fields:Partial<Record<ResearchPreset,Field[]>>={
 drainage_screening:[f('stream_cells','Channel threshold (contributing cells)',100,1,250000,1),f('height_threshold_m','Relative drainage height (m)',2,0,1000,.1)],
 hydrology_research:[f('stream_cells','Channel threshold (contributing cells)',100,1,250000,1),f('mfd_exponent','MFD routing exponent',1.1,.5,8,.1)],
 natural_uncertainty:[f('sigma_m','DEM error standard deviation (m)',.5,.001,100,.001),f('samples','Monte Carlo samples per model',32,20,128,1)],
 optical_ecology:[f('ndvi_threshold','NDVI screening threshold',.3,-1,1,.01)],
 natural_site_diagnosis:folds,terrain_ecology:folds,landcover_model:[...folds,f('trees','Classifier tree count',64,16,128,1),f('min_leaf','Classifier minimum leaf samples',3,1,100,1),f('max_training_cells','Classifier training cap per fold',12000,200,50000,1)],
 raster_spatial:[f('permutations','Spatial permutation count',99,19,999,1)],
 raster_temporal:[f('slope_threshold','Absolute trend threshold (units/day)',0,0,1e9,.001)],
 lidar_research:[f('neighbors','PCA neighborhood size',16,3,64,1)]
};
export function validOptions(task:ResearchPreset|'',values:Record<string,string>){return (fields[task as ResearchPreset]??[]).every(d=>{const raw=values[d.key];if(raw===undefined)return true;const n=Number(raw);return raw.trim()!==''&&Number.isFinite(n)&&n>=d.min&&n<=d.max&&(d.step!==1||Number.isInteger(n));});}
export function numericOptions(task:ResearchPreset|'',values:Record<string,string>):Record<string,number>{return Object.fromEntries((fields[task as ResearchPreset]??[]).filter(d=>values[d.key]!==undefined).map(d=>[d.key,Number(values[d.key])]));}
export default function GuidedParameters({task,values,onChange}:{task:ResearchPreset|'';values:Record<string,string>;onChange:(value:Record<string,string>)=>void}){
 const config=fields[task as ResearchPreset]??[];
 if(!config.length)return null;
 return <fieldset className="research-step"><legend>Analysis parameters</legend>
 {config.map(d=><label key={d.key}>{d.label}<input type="number" min={d.min} max={d.max} step="any" value={values[d.key]??String(d.initial)} onChange={e=>onChange({...values,[d.key]:e.target.value})}/></label>)}
 <button type="button" onClick={()=>onChange({})}>Restore workflow defaults</button>
 <p>Parameters apply to all comparable steps where required. Confirm physical meaning before approval.</p>
 {!validOptions(task,values)&&<p role="alert">Enter parameters within their allowed ranges.</p>}</fieldset>;
}
