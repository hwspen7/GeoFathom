/** Read only reviewed local model artifacts. Never execute upstream Python. */
export type BuildingMode='fast'|'precision'|'sam'|'research'|'unified';
type Footprint=GeoJSON.Feature<GeoJSON.Polygon|GeoJSON.MultiPolygon,{instance_id:number;pixel_area:number;area_m2?:number;perimeter_m?:number}>;
export type LocalBuilding={mode:BuildingMode;sourceHash:string;receiptHash:string;model:string;
  features:Footprint[];unknownPixels:number;validPixels:number;geoHash:string;disagreement:number|null};
const hex=(v:unknown):v is string=>typeof v==='string'&&/^[0-9a-f]{64}$/.test(v);
const numeric=(v:unknown):v is number=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
const record=(v:unknown):v is Record<string,unknown>=>!!v&&typeof v==='object'&&!Array.isArray(v);

export function validateLocalBuilding(manifest:unknown,collection:unknown,geoHash:string,sourceHash:string):LocalBuilding{
  if(!record(manifest)||!record(collection)||!hex(sourceHash)||manifest.source_sha256!==sourceHash||
    !hex(manifest.sha256)||!record(manifest.artifacts)||manifest.artifacts['footprints.geojson']!==geoHash||
    !hex(geoHash)||!record(manifest.geometry)||!record(manifest.model)||
    !['fast','precision','sam','research','unified'].includes(String(manifest.mode))||
    manifest.qualification!=='operator_local_candidate_not_independent_accuracy'||
    !(manifest.geometry.valid_geometry===true&&manifest.geometry.positive_area_overlap===0||
      manifest.mode==='unified'&&manifest.schema==='building-unified-stream'&&manifest.geometry.exact_native_pixel_support===true&&manifest.geometry.outward_expansion_guard===true)||
    !numeric(manifest.valid_pixels)||!numeric(manifest.unknown_pixels)||
    collection.type!=='FeatureCollection'||!Array.isArray(collection.features)||
    collection.features.length!==manifest.geometry.features||collection.features.length>100000)
    throw new Error('Local building manifest, source or footprint checksum does not match.');
  let vertices=0;const ids=new Set<number>();const features:Footprint[]=[];
  function polygon(coords:unknown):coords is GeoJSON.Position[][]{
    if(!Array.isArray(coords)||!coords.length)return false;
    return coords.every(ring=>{
      if(!Array.isArray(ring)||ring.length<4)return false;
      vertices+=ring.length;
      if(vertices>1500000)return false;
      if(!ring.every(p=>Array.isArray(p)&&p.length===2&&typeof p[0]==='number'&&typeof p[1]==='number'&&
        Number.isFinite(p[0])&&Number.isFinite(p[1])&&Math.abs(p[0])<=180&&Math.abs(p[1])<=90))return false;
      const a=ring[0],b=ring[ring.length-1];return a[0]===b[0]&&a[1]===b[1];
    });
  }
  for(const raw of collection.features){
    if(!record(raw)||raw.type!=='Feature'||!record(raw.geometry)||!record(raw.properties))throw new Error('Invalid footprint feature.');
    const g=raw.geometry,p=raw.properties,id=p.instance_id;
    if(typeof id!=='number'||!Number.isSafeInteger(id)||id<=0||ids.has(id)||!numeric(p.pixel_area)||
      !(g.type==='Polygon'&&polygon(g.coordinates)||g.type==='MultiPolygon'&&Array.isArray(g.coordinates)&&
        g.coordinates.length>0&&g.coordinates.every(polygon)))throw new Error('Invalid, duplicate or oversized building polygon.');
    ids.add(id);
    const properties:Footprint['properties']={instance_id:id,pixel_area:p.pixel_area};
    if(numeric(p.area_m2))properties.area_m2=p.area_m2;
    if(numeric(p.perimeter_m))properties.perimeter_m=p.perimeter_m;
    features.push({type:'Feature',geometry:g as unknown as Footprint['geometry'],properties});
  }
  const disagreement=record(manifest.disagreement)&&numeric(manifest.disagreement.disagreement_fraction_of_union)?
    manifest.disagreement.disagreement_fraction_of_union:null;
  return {mode:manifest.mode as BuildingMode,sourceHash,receiptHash:manifest.sha256,model:String(manifest.model.name||'unknown').slice(0,80),
    features,unknownPixels:manifest.unknown_pixels,validPixels:manifest.valid_pixels,geoHash,disagreement};
}

export async function readLocalBuilding(manifest:File,geo:File,sourceHash:string){
  if(manifest.size>2*1024*1024||geo.size>64*1024*1024)throw new Error('Local building artifacts exceed the import budget.');
  if(!globalThis.crypto?.subtle)throw new Error('Use a secure origin to verify local artifact SHA-256.');
  const bytes=await geo.arrayBuffer();
  const digest=await crypto.subtle.digest('SHA-256',bytes);
  const hash=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('');
  return validateLocalBuilding(JSON.parse(await manifest.text()),JSON.parse(new TextDecoder().decode(bytes)),hash,sourceHash);
}
