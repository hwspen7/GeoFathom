// @vitest-environment jsdom
import {afterEach,expect,it,vi} from 'vitest';
import {cleanup,fireEvent,render,screen} from '@testing-library/react';
import ResearchFusionCube from './ResearchFusionCube';
import ResearchTrustedSources from './ResearchTrustedSources';
import type {RasterAsset} from './api';
const api=vi.hoisted(()=>({prepareElevationSource:vi.fn(),planRegionalSources:vi.fn(),queueRegionalSources:vi.fn(),registerRegionalSources:vi.fn(),queueFusionCalibration:vi.fn(),listFusionCalibrations:vi.fn(),queueFusionCube:vi.fn(),getGISJob:vi.fn(),cancelGISJob:vi.fn(),downloadRemoteDiskJob:vi.fn(),registerRemoteJobImagery:vi.fn(),discoverTrustedSources:vi.fn(),downloadTrustedSource:vi.fn(),createFusionTarget:vi.fn(),gridResearchCloud:vi.fn()}));
vi.mock('./api',()=>api);
afterEach(()=>{cleanup();vi.clearAllMocks();});
const assets=[{id:'a',sha256:'a'.repeat(64),name:'Optical',bands:3}] as RasterAsset[];
const props={projectId:'project',token:'operator',assets,disabled:false,onCreated:vi.fn()};
const fill=(label:string,value:string)=>fireEvent.change(screen.getByLabelText(label,{exact:true}),{target:{value}});
it('submits approved UTC dates and calibrated uncertainty without selecting the result',async()=>{
 api.queueFusionCube.mockResolvedValue({id:'job',status:'completed'});
 render(<ResearchFusionCube {...props}/>);
 expect(screen.getByRole('button',{name:'Build temporal fusion cube'})).toHaveProperty('disabled',true);
 fill('Cube target grid','a');fill('Calibrated sensor series name','Sentinel-2A');
 for(let i=1;i<=3;i++){
  fill('Observation '+i+' date','2025-01-0'+i);
  for(const role of ['RED','NIR']){
   fill(`Observation ${i} ${role} asset`,'a');fill(`Observation ${i} ${role} band`,role==='RED'?'1':'2');
   fill(`Observation ${i} ${role} standard uncertainty`,'.01');fill(`Observation ${i} ${role} binary QA band (optional)`,'3');
  }
 }
 fill('Calibration and error evidence','Independent standard errors from sensor calibration report.');
 fireEvent.click(screen.getByLabelText('Confirm physical roles, calibration, temporal validity and error model'));
 fireEvent.click(screen.getByRole('button',{name:'Build temporal fusion cube'}));
 await screen.findByText('Cube: completed');
 expect(api.queueFusionCube).toHaveBeenCalledWith('project','operator',expect.objectContaining({products:['ndvi'],temporal_correlation:[[1,0,0],[0,1,0],[0,0,1]],epochs:expect.arrayContaining([expect.objectContaining({datetime:'2025-01-01T00:00:00Z',channels:expect.objectContaining({red:expect.objectContaining({sd:.01,quantity:'reflectance',quality:expect.objectContaining({band:3,scheme:'binary'})})})})])}));
 expect(props.onCreated).not.toHaveBeenCalled();
});
it('requires renewed confirmation after the approved error model changes',()=>{
 render(<ResearchFusionCube {...props}/>);
 fireEvent.click(screen.getByLabelText('Confirm physical roles, calibration, temporal validity and error model'));
 fill('Between-date error correlation','.3');
 expect(screen.getByLabelText('Confirm physical roles, calibration, temporal validity and error model')).toHaveProperty('checked',false);
});
it('retains explicit source selection and rejects automatic source approval',async()=>{
 api.discoverTrustedSources.mockResolvedValue({candidates:[{collection:'cop-dem-glo-30',item:'tile',role:'data',manifest_sha256:'b'.repeat(64),quantity:'dsm',unit:'m',vertical_datum:'EGM2008',start_datetime:'2021',end_datetime:'2021'}]});
 render(<ResearchTrustedSources {...props}/>);
 fill('Source WGS84 bounds','-83.05,39.98,-83.02,40.01');
 fireEvent.click(screen.getByRole('button',{name:'Find terrain, radar or LiDAR data'}));
 await screen.findByText('Select a catalog asset to acquire.');
 expect(api.downloadTrustedSource).not.toHaveBeenCalled();fill('Available source asset','b'.repeat(64));
 expect(screen.getByRole('button',{name:'Acquire selected source'})).toHaveProperty('disabled',true);
 expect(screen.getByText(/The catalog date is not a survey epoch/)).toBeTruthy();
});

it('previews regional dates and invalidates approval when the region changes',async()=>{
 const Preparation=(await import('./ResearchFusionPreparation')).default;
 api.planRegionalSources.mockResolvedValue({plan_sha256:'b'.repeat(64),selected_platform:'sentinel-2c',asset_count:10,epochs:[{datetime:'2025-04-23T16:32:39Z'}],catalog_exhaustive:{optical:true},qualification:'Actual QA coverage is checked at preparation.'});
 render(<Preparation {...props}/>);
 fill('Regional WGS84 bounds','-83.04,39.995,-83.035,40');fill('Regional start date','2025-04-01');fill('Regional end date','2025-09-30');
 fireEvent.click(screen.getByRole('button',{name:'Plan regional acquisitions'}));
 await screen.findByText('sentinel-2c · 10 source assets');
 expect(api.queueRegionalSources).not.toHaveBeenCalled();expect(screen.getByRole('button',{name:'Prepare approved regional sources'})).toHaveProperty('disabled',true);
 fireEvent.click(screen.getByLabelText('Confirm these acquisition dates and transfer budget'));
 fill('Minimum actual valid fraction','.9');
 expect(screen.queryByLabelText('Reviewed regional source plan')).toBeNull();expect(api.queueRegionalSources).not.toHaveBeenCalled();
});
it('queues a frozen calibration with independent reference uncertainty',async()=>{
 const Preparation=(await import('./ResearchFusionPreparation')).default;
 api.queueFusionCalibration.mockResolvedValue({id:'cal',kind:'fusion_calibrate',status:'completed'});
 render(<Preparation {...props}/>);
 for(const label of ['Calibration candidate raster','Independent reference raster','Spatial control roles raster'])fill(label,'a');
 fill('Candidate random standard uncertainty','.01');fill('Reference standard uncertainty','.002');fill('Predeclared maximum check RMSE','.02');
 fill('Independent calibration dataset ID','independent-controls');fill('Reference collection and independence evidence','Separate field observations with geographically disjoint check controls.');
 fireEvent.click(screen.getByLabelText('Confirm independent controls, error units and frozen acceptance threshold'));
 fireEvent.click(screen.getByRole('button',{name:'Fit and independently check calibration'}));await screen.findByText('Calibration: completed');
 expect(api.queueFusionCalibration).toHaveBeenCalledWith('project','operator',expect.objectContaining({reference_sd:.002,maximum_check_rmse:.02,mode:'offset'}));
 expect(props.onCreated).not.toHaveBeenCalled();
});

it('prepares a declared storm timeline without executing or approving it',async()=>{
 const Storm=(await import('./ResearchStormScenario')).default,prepare=vi.fn(),invalidate=vi.fn();render(<Storm disabled={false} onPrepare={prepare} onInvalidate={invalidate}/>);
 fill('Equal-duration rainfall weights','0,1');fireEvent.click(screen.getByRole('button',{name:'Prepare storm scenario for review'}));
 expect(prepare).toHaveBeenCalledWith(expect.objectContaining({steps:[expect.objectContaining({tool:'hydrology_diffusive_wave',params:expect.objectContaining({runoff_timing:'cumulative_scs',rainfall_weights:[0,1]})})]}));
 fill('Equal-duration rainfall weights','-1,2');fireEvent.click(screen.getByRole('button',{name:'Prepare storm scenario for review'}));expect(prepare).toHaveBeenCalledTimes(1);expect(screen.getByRole('alert')).toBeTruthy();
});

it('requires renewed elevation confirmation when the chosen band changes',async()=>{
 const Elevation=(await import('./ResearchElevationSource')).default;render(<Elevation {...props}/>);
 fill('Elevation source raster','a');fireEvent.click(screen.getByLabelText('Confirm this band contains metre elevations'));
 expect(screen.getByRole('button',{name:'Create terrain elevation source'})).toHaveProperty('disabled',false);
 fill('Physical elevation band','2');expect(screen.getByRole('button',{name:'Create terrain elevation source'})).toHaveProperty('disabled',true);
});
