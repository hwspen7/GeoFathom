import {describe,it,expect} from 'vitest';
import {validateLocalBuilding} from './localBuildingArtifacts';

const sha='a'.repeat(64),geoHash='b'.repeat(64);
function fixture(){
  return {manifest:{mode:'precision',source_sha256:sha,sha256:sha,artifacts:{'footprints.geojson':geoHash},
    geometry:{valid_geometry:true,positive_area_overlap:0,features:1},model:{name:'pix2poly'},
    qualification:'operator_local_candidate_not_independent_accuracy',valid_pixels:100,unknown_pixels:0},
    collection:{type:'FeatureCollection',features:[{type:'Feature',properties:{instance_id:1,pixel_area:12},
      geometry:{type:'Polygon',coordinates:[[[0,0],[1,0],[1,1],[0,0]]]}}]}};
}
describe('local building artifact contracts',()=>{
  it('accepts a matching source and geographic footprint',()=>{
    const {manifest,collection}=fixture();
    expect(validateLocalBuilding(manifest,collection,geoHash,sha).features).toHaveLength(1);
  });
  it('rejects mismatched hashes and projected coordinates',()=>{
    const {manifest,collection}=fixture();
    expect(()=>validateLocalBuilding(manifest,collection,'c'.repeat(64),sha)).toThrow();
    collection.features[0].geometry.coordinates[0][1][0]=500000;
    expect(()=>validateLocalBuilding(manifest,collection,geoHash,sha)).toThrow();
  });
  it('rejects duplicate IDs',()=>{
    const {manifest,collection}=fixture();manifest.geometry.features=2;
    collection.features.push(collection.features[0]);
    expect(()=>validateLocalBuilding(manifest,collection,geoHash,sha)).toThrow();
  });
});

it('accepts unified streaming geometry with an explicit native support contract',()=>{
  const {manifest,collection}=fixture();
  const unified={...manifest,mode:'unified',schema:'building-unified-stream',geometry:{features:1,exact_native_pixel_support:true,outward_expansion_guard:true}};
  expect(validateLocalBuilding(unified,collection,geoHash,sha).mode).toBe('unified');
  expect(()=>validateLocalBuilding({...unified,geometry:{...unified.geometry,exact_native_pixel_support:false}},collection,geoHash,sha)).toThrow();
});
