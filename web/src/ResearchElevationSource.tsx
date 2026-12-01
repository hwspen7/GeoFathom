import {useRef,useState,useEffect} from 'react';
import {prepareElevationSource,type RasterAsset} from './api';
export default function ResearchElevationSource(p:{projectId:string|null;token:string;assets:RasterAsset[];disabled:boolean;onCreated:(asset:RasterAsset)=>void}){
 const [id,setId]=useState(''),[band,setBand]=useState('1'),[datum,setDatum]=useState(''),[confirmed,setConfirmed]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState('');const alive=useRef(true),locked=useRef(false);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;};},[]);
 function change(fn:()=>void){fn();setConfirmed(false);setError('');}
 return <details><summary>Prepare terrain elevation band</summary><fieldset disabled={p.disabled||busy||!p.projectId||!p.token}>
 <p>Extract a physical metre elevation band from a regional DSM or LiDAR surface grid. The native grid, missing cells and height datum are retained. This does not convert DSM to bare-ground DTM.</p>
 <label>Elevation source raster<select aria-label="Elevation source raster" value={id} onChange={e=>change(()=>setId(e.target.value))}><option value="">Choose source</option>{p.assets.filter(a=>/^[0-9a-f]{64}$/.test(a.sha256??'')).map(a=><option value={a.id} key={a.id}>{a.name}</option>)}</select></label>
 <label>Physical elevation band<input type="number" min="1" max="64" value={band} onChange={e=>change(()=>setBand(e.target.value))}/></label>
 <label>Declared height datum (if absent from source)<input value={datum} onChange={e=>change(()=>setDatum(e.target.value))}/></label>
 <label className="gis-check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> Confirm this band contains metre elevations</label>
 <button type="button" disabled={!confirmed||!id} onClick={()=>void(async()=>{
  if(locked.current)return;locked.current=true;setBusy(true);setError('');
  try{const source=p.assets.find(a=>a.id===id);if(!source?.sha256)throw Error('Choose a hashed elevation source.');const result=await prepareElevationSource(p.projectId!,p.token,{image_id:id,image_sha256:source.sha256,band:Number(band),vertical_datum:datum||null,confirm_elevation_metres:true});if(alive.current){p.onCreated(result.asset);setConfirmed(false);}}
  catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e));}finally{locked.current=false;if(alive.current)setBusy(false);}
 })()}>Create terrain elevation source</button>{error&&<p role="alert">{error}</p>}
 </fieldset></details>;
}
