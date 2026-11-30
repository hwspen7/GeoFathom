// @vitest-environment jsdom
import {afterEach,expect,it,vi} from 'vitest';
import {cleanup,fireEvent,render,screen} from '@testing-library/react';
import ResearchFusionCube from './ResearchFusionCube';
import ResearchTrustedSources from './ResearchTrustedSources';
import type {RasterAsset} from './api';
const api=vi.hoisted(()=>({queueFusionCube:vi.fn(),getGISJob:vi.fn(),cancelGISJob:vi.fn(),downloadRemoteDiskJob:vi.fn(),registerRemoteJobImagery:vi.fn(),discoverTrustedSources:vi.fn(),downloadTrustedSource:vi.fn(),createFusionTarget:vi.fn(),gridResearchCloud:vi.fn()}));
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
