import {useEffect,useState,useRef} from 'react';
import {researchStepEvidence,researchMapPreview,type ResearchMapPreview} from './api';
type Preview={protocol:string;quantity:string;unit:string;grid:{shape:number[];affine:number[];crs:string};rows:number;cols:number;row_edges:number[];column_edges:number[];means:(number|null)[];counts:number[];minimum:number;maximum:number;valid_pixels:number;qualification:string};
const fmt=(v:number)=>v.toLocaleString(undefined,{maximumFractionDigits:5});
export function NativeRasterPreview({data}:{data:Preview}){
 const [h,w]=data.grid.shape;const [dx,,x0,,dy,y0]=data.grid.affine;
 const height=Math.max(80,Math.min(240,300*h*Math.abs(dy)/(w*Math.abs(dx))));
 const color=(v:number)=>{const k=data.maximum===data.minimum ? .5 : (v-data.minimum)/(data.maximum-data.minimum);return 'hsl('+String(220-200*k)+' 68% '+String(35+20*k)+'%)';};
 return <figure className="research-step" style={{margin:0}} aria-label="Native raster scientific preview">
 <figcaption><strong>{data.quantity}</strong> · {data.unit}</figcaption>
 <svg role="img" aria-label={data.quantity+' native grid block means'} viewBox={'0 0 300 '+height} width="100%" style={{background:'var(--surface-muted,#e2e8f0)'}}>
 {data.means.map((v,j)=>{const r=Math.floor(j/data.cols),c=j%data.cols;return <rect key={j} x={300*data.column_edges[c]/w} y={height*data.row_edges[r]/h} width={300*(data.column_edges[c+1]-data.column_edges[c])/w} height={height*(data.row_edges[r+1]-data.row_edges[r])/h} fill={v===null?'transparent':color(v)}><title>{v===null?'NoData':fmt(v)+' · '+data.counts[j]+' native cells'}</title></rect>;})}
 </svg>
 <div style={{height:8,background:'linear-gradient(90deg,'+color(data.minimum)+','+color(data.maximum)+')'}}/>
 <div style={{display:'flex',justifyContent:'space-between'}}><span>{fmt(data.minimum)}</span><span>{fmt(data.maximum)}</span></div>
 <p>{data.grid.crs} · X {fmt(x0)}–{fmt(x0+w*dx)} m · Y {fmt(y0+h*dy)}–{fmt(y0)} m</p>
 <p>{data.valid_pixels.toLocaleString()} native cells · {data.qualification}</p></figure>;
}
function Table({caption,headers,rows}:{caption:string;headers:string[];rows:unknown[][]}){
 return <div className="research-step" style={{overflowX:'auto'}}><table><caption>{caption}</caption><thead><tr>{headers.map(h=><th key={h} scope="col">{h}</th>)}</tr></thead><tbody>{rows.slice(0,128).map((row,j)=><tr key={j}>{row.map((v,k)=><td key={k}>{typeof v==='number'?fmt(v):String(v??'—')}</td>)}</tr>)}</tbody></table>{rows.length>128&&<p>First 128 rows shown; download the full verified evidence.</p>}</div>;
}
export default function ResearchEvidenceView({projectId,token,runId,stepId,onMap}:{projectId:string;token:string;runId:string;stepId:string;onMap:(value:ResearchMapPreview|null)=>void}){
 const [state,setState]=useState<{key:string;result:Record<string,unknown>}|null>(null),[error,setError]=useState<{key:string;message:string}|null>(null);
 const key=projectId+':'+runId+':'+stepId;
 const [mapBusy,setMapBusy]=useState(false),[mapError,setMapError]=useState('');
 const generation=useRef(0);
 useEffect(()=>{generation.current++;setMapBusy(false);setMapError('');return()=>{generation.current++;};},[projectId,token,runId,stepId]);
 useEffect(()=>{let disposed=false;setState(null);setError(null);researchStepEvidence(projectId,token,runId,stepId).then(v=>{if(!disposed)setState({key,result:v.result});}).catch(e=>{if(!disposed)setError({key,message:e instanceof Error?e.message:String(e)});});return()=>{disposed=true;};},[projectId,token,runId,stepId,key]);
 if(error?.key===key)return <p role="alert">{error.message}</p>;
 if(state?.key!==key)return <p>Loading verified evidence…</p>;
 const d=state.result,preview=d.preview as Preview|undefined;
 const matrix=(d.confusion_matrix??d.confusion_matrix_reference_rows) as number[][]|undefined;
 const classes=d.classes as number[]|undefined;
 const transitions=d.transitions as unknown[][]|undefined,hindcast=d.hindcast_rows as unknown[][]|undefined;
 return <>{preview?.protocol==='native_block_mean_v1'&&<><NativeRasterPreview data={preview}/><button type="button" disabled={mapBusy} onClick={async()=>{const stamp=generation.current;setMapBusy(true);setMapError('');try{const layer=await researchMapPreview(projectId,token,runId,stepId);if(stamp===generation.current)onMap(layer);}catch(e){if(stamp===generation.current)setMapError(e instanceof Error?e.message:String(e));}finally{if(stamp===generation.current)setMapBusy(false);}}}>Show verified result on map</button><button type="button" onClick={()=>{generation.current++;setMapBusy(false);onMap(null);}}>Clear research map</button>{mapError&&<p role="alert">{mapError}</p>}</>}
 {matrix&&classes&&<Table caption="Reference × predicted confusion matrix" headers={['Reference / prediction',...classes.map(String)]} rows={matrix.map((row,j)=>[classes[j],...row])}/>}
 {transitions&&<Table caption="Observed class transitions" headers={['Before','After','Cells','Area (m²)','Fraction']} rows={transitions}/>}
 {hindcast&&<Table caption="Strictly future hindcast" headers={['Acquisition day','Pairs','Trend RMSE','Persistence RMSE']} rows={hindcast}/>}</>;
}
