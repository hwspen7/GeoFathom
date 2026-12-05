import {test,expect} from './coverage-fixture';
import {activateWorkspaceModule} from './workspace-ui';
import {readFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {resolve} from 'node:path';

test('Research Agent approves a real DAG and downloads verified project evidence',async({page})=>{
 const api='http://127.0.0.1:8000';
 const projectResponse=await page.request.post(api+'/projects',{data:{name:'Research agent acceptance '+Date.now()}});
 expect(projectResponse.status(),await projectResponse.text()).toBe(201);
 const project=(await projectResponse.json()).id as string;
 const feature=await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Research study area',
   geometry:{type:'Polygon',coordinates:[[[-83,40],[-82.999,40],[-82.999,40.001],[-83,40.001],[-83,40]]]}}});
 expect(feature.status(),await feature.text()).toBe(201);
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from(
   'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});
 await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Survey');
 await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Project feature tree'})
   .getByRole('button',{name:'Research study area',exact:true}).click();
 await activateWorkspaceModule(page,'Assistant');
 await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin');
 // Refuse optimization without approved sources before starting any run.
 await panel.getByLabel('Research planning mode').selectOption('building_optimization');
 await panel.getByLabel('Research question').fill('Optimize building recall.');
 await panel.getByRole('button',{name:'Propose research plan'}).click();
 await expect(panel.getByRole('alert')).toContainText(/missing|select|choose|confirm|image|raster/i);
 await expect(panel.getByRole('region',{name:'Proposed research plan'})).toHaveCount(0);
 const runs=await page.request.get(api+'/projects/'+project+'/research/runs',{headers:{'X-GeoFathom-Admin-Token':process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin'}});
 expect(runs.status()).toBe(200);
 expect((await runs.json()).runs).toHaveLength(0);
 await panel.getByLabel('Research question').fill('Measure the selected polygon and review project topology.');
 await panel.getByLabel('Research planning mode').selectOption('vector_review');
 await panel.getByRole('button',{name:'Propose research plan'}).click();
 const plan=panel.getByRole('region',{name:'Proposed research plan'});
 await expect(plan.getByRole('heading',{name:'Project vector review'})).toBeVisible();
 await expect(plan.getByText('area · measure',{exact:true})).toBeVisible();
 await expect(plan.getByText('statistics · spatial_statistics',{exact:true})).toBeVisible();
 await expect(plan.getByText('Preregistered criteria',{exact:true})).toBeVisible();
 await plan.getByRole('button',{name:'Approve and execute research'}).click();
 const execution=page.getByRole('complementary',{name:'Results monitor'}).getByRole('region',{name:'Research execution'});
 await expect(execution).toBeVisible();
 expect(await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Research execution'}).count()).toBe(0);
 await expect(execution.getByRole('status')).toHaveText('Research status: completed',{timeout:45000});
 const decisions=execution.getByRole('region',{name:'Research decisions'});
 await expect(decisions.getByText('satisfied',{exact:true})).toBeVisible({timeout:15000});
 await expect(execution.getByText('statistics · completed',{exact:true})).toBeVisible();
 await execution.getByRole('button',{name:'Preview features on map'}).click();
 await execution.getByRole('button',{name:'Review statistics',exact:true}).click();
 await expect(execution.getByText('matching features',{exact:true})).toBeVisible();
 await execution.getByRole('button',{name:'AI evidence review',exact:true}).click();
 await expect(execution.getByLabel('Research review question')).toBeVisible();
 await expect(execution.getByRole('button',{name:'Analyze evidence',exact:true})).toBeDisabled();
 await execution.getByRole('button',{name:'Export',exact:true}).click();
 const downloadEvent=page.waitForEvent('download');
 await execution.getByRole('button',{name:'Download research report'}).click();
 const download=await downloadEvent;
 expect(download.suggestedFilename()).toMatch(/^research-.*\.json$/);
 const path=await download.path();expect(path).not.toBeNull();
 const document=JSON.parse(await readFile(path!,'utf8'));
 expect(document.complete).toBe(true);
 expect(document.project_id).toBe(project);
 expect(document.sections).toHaveLength(4);
 expect(document.decisions.hypotheses[0].status).toBe('satisfied');
 expect(document.sections.find((s:{step:string})=>s.step==='area').metrics.area_m2).toBeGreaterThan(9000);
 expect(document.sections.find((s:{step:string})=>s.step==='features').metrics.matching_features).toBe(1);
 expect(document.report_sha256).toMatch(/^[0-9a-f]{64}$/);
 await execution.getByRole('button',{name:'Overview',exact:true}).click();
 const revision=execution.getByRole('region',{name:'Dynamic DAG revision',exact:true});
 await revision.getByRole('button',{name:'Dynamic DAG revision',exact:true}).click();
 await expect(revision.getByLabel('Revision model pass budget')).toHaveValue('0');
 await revision.getByLabel('Revision job budget').selectOption('1');
 for(const label of ['measure','spatial select','spatial statistics','topology qa'])await revision.getByRole('checkbox',{name:label,exact:true}).uncheck();
 await expect(revision.getByRole('button',{name:'Propose DAG revision'})).toBeDisabled();
 await expect(revision.getByRole('button',{name:'Authorize and execute one revision'})).toBeDisabled();
 await revision.getByRole('checkbox',{name:'topology qa',exact:true}).check();
 await expect(revision.getByRole('button',{name:'Propose DAG revision'})).toBeEnabled();
});


test('Point cloud research uploads real XYZ data, executes local geometry and exports verified evidence',async({page})=>{
 const api='http://127.0.0.1:8000';
 const created=await page.request.post(api+'/projects',{data:{name:'Natural science point cloud '+Date.now()}});
 expect(created.status(),await created.text()).toBe(201);
 const project=(await created.json()).id as string;
 const feature=await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Point cloud study area',
   geometry:{type:'Polygon',coordinates:[[[-83,40],[-82.999,40],[-82.999,40.001],[-83,40.001],[-83,40]]]}}});
 expect(feature.status(),await feature.text()).toBe(201);
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from(
   'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Survey');
 await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Project feature tree'})
   .getByRole('button',{name:'Point cloud study area',exact:true}).click();
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin');
 await panel.getByRole('button',{name:'Sources',exact:true}).click();
 const csv='x,y,z\n'+Array.from({length:64},(_,j)=>[329314+j%8,4429724+Math.floor(j/8),12].join(',')).join('\n');
 await panel.getByLabel('Cloud file').setInputFiles({name:'plane.csv',mimeType:'text/csv',buffer:Buffer.from(csv)});
 await panel.getByLabel('Projected metre EPSG').fill('32617');
 await panel.getByLabel('Declared vertical datum (metres)').fill('NAVD88');
 await panel.getByRole('button',{name:'Upload approved cloud'}).click();
 await expect(panel.getByLabel('Source cloud')).not.toHaveValue('');
 await panel.getByRole('button',{name:'Plan',exact:true}).click();
 await panel.getByLabel('Research planning mode').selectOption('lidar_research');
 await panel.getByLabel('Research question').fill('Measure point cloud quality and planar geometry.');
 await panel.getByRole('button',{name:'Propose research plan'}).click();
 const plan=panel.getByRole('region',{name:'Proposed research plan'});
 await expect(plan.getByRole('heading',{name:'Point cloud quality and local geometry'})).toBeVisible();
 await plan.getByRole('button',{name:'Approve and execute research'}).click();
 const execution=page.getByRole('complementary',{name:'Results monitor'}).getByRole('region',{name:'Research execution'});
 await expect(execution.getByRole('status')).toHaveText('Research status: completed',{timeout:45000});
 await execution.getByRole('button',{name:'Review geometry',exact:true}).click();
 await expect(execution.getByText('mean roughness m',{exact:true})).toBeVisible();
 await execution.getByRole('button',{name:'Export',exact:true}).click();
 const event=page.waitForEvent('download');await execution.getByRole('button',{name:'Download research report'}).click();
 const download=await event;const path=await download.path();expect(path).not.toBeNull();
 const report=JSON.parse(await readFile(path!,'utf8'));
 expect(report.complete).toBe(true);expect(report.sections).toHaveLength(2);
 expect(report.sections.find((s:{step:string})=>s.step==='quality').metrics.unique_points).toBe(64);
 expect(report.sections.find((s:{step:string})=>s.step==='geometry').metrics.mean_roughness_m).toBeCloseTo(0,9);
});


test('Adaptive drainage workflow checks native scale, seals selected parameters and maps verified HAND evidence',async({page})=>{
 test.setTimeout(120000);
 const fixture=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box,mapping
from imagery.store import store_upload
with tempfile.TemporaryDirectory() as directory:
 p=Path(directory)/'adaptive-dem.tif'
 yy,xx=np.indices((64,64))
 with rasterio.open(p,'w',driver='GTiff',width=64,height=64,count=1,dtype='float32',
   crs='EPSG:32617',transform=from_origin(500000,4500000,10,10),nodata=-9999) as ds:
  ds.write((100-yy+.2*xx).astype(np.float32),1)
  ds.update_tags(VERTICAL_DATUM='NAVD88')
 meta=store_upload(p,'Adaptive drainage reference DEM.tif')
 geometry=transform_geom('EPSG:32617','EPSG:4326',mapping(box(500040,4499400,500600,4499960)))
 print(json.dumps({'id':meta['id'],'geometry':geometry}))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'}));
 const api='http://127.0.0.1:8000';
 const created=await page.request.post(api+'/projects',{data:{name:'Adaptive drainage '+Date.now()}});
 expect(created.status(),await created.text()).toBe(201);
 const project=(await created.json()).id as string;
 const feature=await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Adaptive drainage AOI',geometry:fixture.geometry}});
 expect(feature.status(),await feature.text()).toBe(201);
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from(
   'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Survey');
 await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Project feature tree'})
   .getByRole('button',{name:'Adaptive drainage AOI',exact:true}).click();
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin');
 await panel.getByRole('button',{name:'Sources',exact:true}).click();
 await panel.getByLabel('Research DEM').selectOption(fixture.id);
 await panel.getByLabel('Confirm DEM elevations in meters').check();
 await panel.getByRole('button',{name:'Plan',exact:true}).click();
 await panel.getByLabel('Research planning mode').selectOption('drainage_screening');
 await panel.getByLabel('Research question').fill('Screen relative height above drainage.');
 const threshold=panel.getByLabel('Channel threshold (contributing cells)');
 await threshold.fill('0');
 await expect(panel.getByRole('button',{name:'Propose research plan'})).toBeDisabled();
 await threshold.fill('20');
 await panel.getByLabel('Relative drainage height (m)').fill('1.5');
 await panel.getByRole('button',{name:'Check selected inputs'}).click();
 const preflight=panel.getByRole('region',{name:'Workflow source readiness'});
 await expect(preflight.getByText('Adaptive parameter advice')).toBeVisible();
 await expect(preflight.getByText(/stream cells: 10 · 1,000 m²/)).toBeVisible();
 await preflight.getByRole('button',{name:'Use candidate parameters'}).first().click();
 await expect(threshold).toHaveValue('10');
 await expect(panel.getByLabel('Relative drainage height (m)')).toHaveValue('1.5');
 await panel.getByRole('button',{name:'Propose research plan'}).click();
 const plan=panel.getByRole('region',{name:'Proposed research plan'});
 await expect(plan.getByRole('heading',{name:'Drainage-relative terrain screening'})).toBeVisible();
 await expect(plan.locator('pre').first()).toContainText('"stream_cells": 10');
 await plan.getByRole('button',{name:'Approve and execute research'}).click();
 const execution=page.getByRole('complementary',{name:'Results monitor'}).getByRole('region',{name:'Research execution'});
 await expect(execution.getByRole('status')).toHaveText('Research status: completed',{timeout:45000});
 await execution.getByRole('button',{name:'Review height',exact:true}).click();
 await expect(execution.getByRole('img',{name:'Height above drainage native grid block means'})).toBeVisible();
 await execution.getByRole('button',{name:'Show verified result on map'}).click();
 const map=page.getByLabel('Interactive geospatial map');
 await expect(map).toHaveAttribute('data-research-feature-count',/^[1-9][0-9]*$/);
 await expect(page.getByRole('region',{name:'Research map legend'})).toBeVisible();
 await page.getByRole('button',{name:'Clear research overlay'}).click();
 await expect(map).toHaveAttribute('data-research-feature-count','0');
});


test('Research raster alignment creates a derived asset without approving a run',async({page})=>{
 const fixture=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from imagery.store import store_upload
with tempfile.TemporaryDirectory() as directory:
 rows=[]
 for name,size,side in [('Alignment source fixture',2,4),('Alignment template fixture',1,8)]:
  p=Path(directory)/(name+'.tif')
  with rasterio.open(p,'w',driver='GTiff',width=side,height=side,count=1,dtype='float32',
    crs='EPSG:32617',transform=from_origin(500000,4500000,size,size)) as ds:
   ds.write(np.arange(side*side,dtype=np.float32).reshape(side,side),1)
  rows.append(store_upload(p,name+'.tif')['id'])
 print(json.dumps(rows))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'})) as string[];
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';
 const created=await page.request.post(api+'/projects',{data:{name:'Alignment '+Date.now()}});
 expect(created.status(),await created.text()).toBe(201);
 const project=(await created.json()).id as string;
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from(
   'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(token);
 await panel.getByRole('button',{name:'Sources',exact:true}).click();
 const alignment=panel.getByRole('group',{name:'Explicit raster alignment'});
 await alignment.getByLabel('Alignment source').selectOption(fixture[0]);
 await alignment.getByLabel('Alignment template').selectOption(fixture[1]);
 await alignment.getByLabel('Raster semantics',{exact:true}).selectOption('categorical');
 await expect(alignment.getByLabel('Resampling',{exact:true})).toHaveValue('nearest');
 const create=alignment.getByRole('button',{name:'Create aligned raster'});
 await expect(create).toBeDisabled();
 await alignment.getByLabel('Approve this derived grid and resampling method').check();
 const responseEvent=page.waitForResponse(r=>r.url().endsWith('/research/data/align')&&r.request().method()==='POST');
 await create.click();
 const response=await responseEvent;expect(response.status(),await response.text()).toBe(201);
 const result=await response.json();
 expect(result.research_approval).toBe(false);
 await expect(alignment.getByRole('region',{name:'Alignment receipt'})).toContainText('100.00% valid');
 await expect(panel.getByLabel('Research image').locator('option[value="'+result.asset.id+'"]')).toHaveCount(1);
 await expect(panel.getByLabel('Research image')).not.toHaveValue(result.asset.id);
 const runs=await page.request.get(api+'/projects/'+project+'/research/runs',{headers:{'X-GeoFathom-Admin-Token':token}});
 expect(runs.status()).toBe(200);expect((await runs.json()).runs).toHaveLength(0);
});


test('Controlled landscape experiment compares verified common support without model promotion',async({page})=>{
 test.setTimeout(120000);
 const fixture=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box,mapping
from imagery.store import store_upload
with tempfile.TemporaryDirectory() as directory:
 p=Path(directory)/'controlled-landscape.tif'
 yy,xx=np.indices((64,64))
 with rasterio.open(p,'w',driver='GTiff',width=64,height=64,count=1,dtype='uint16',
   crs='EPSG:32617',transform=from_origin(500000,4500000,1,1)) as ds:
  ds.write((1+(xx+yy)%2).astype(np.uint16),1)
 meta=store_upload(p,'Controlled landscape checkerboard.tif')
 geometry=transform_geom('EPSG:32617','EPSG:4326',mapping(box(500004,4499940,500060,4499996)))
 print(json.dumps({'id':meta['id'],'geometry':geometry}))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'}));
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';
 const created=await page.request.post(api+'/projects',{data:{name:'Controlled landscape '+Date.now()}});
 expect(created.status(),await created.text()).toBe(201);
 const project=(await created.json()).id as string;
 const feature=await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Experiment AOI',geometry:fixture.geometry}});
 expect(feature.status(),await feature.text()).toBe(201);
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from(
   'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Survey');
 await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Project feature tree'}).getByRole('button',{name:'Experiment AOI',exact:true}).click();
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(token);
 await panel.getByLabel('Research question').fill('Compare four and eight neighbor landscape connectivity.');
 await panel.getByLabel('Experiment protocol').selectOption('connectivity');
 await panel.getByRole('button',{name:'Prepare controlled experiment'}).click();
 await expect(panel.getByRole('region',{name:'Scientific design preview'})).toContainText('needs inputs');
 await panel.getByRole('button',{name:'Configure required inputs'}).click();
 await panel.getByLabel('Research image').selectOption(fixture.id);
 await panel.getByLabel('Confirm native raster band semantics, units and aligned class codes or dates').check();
 await panel.getByRole('button',{name:'Plan',exact:true}).click();
 await panel.getByRole('button',{name:'Recheck and prepare this design'}).click();
 const plan=panel.getByRole('region',{name:'Proposed research plan'});
 await expect(plan.getByRole('heading',{name:'Controlled experiment: connectivity'})).toBeVisible();
 const runs=await page.request.get(api+'/projects/'+project+'/research/runs',{headers:{'X-GeoFathom-Admin-Token':token}});
 expect((await runs.json()).runs).toHaveLength(0);
 await plan.getByRole('button',{name:'Approve and execute research'}).click();
 const execution=page.getByRole('region',{name:'Research execution'});
 await expect(execution.getByRole('status')).toHaveText('Research status: completed',{timeout:45000});
 const comparison=execution.getByRole('region',{name:'Controlled experiment comparison'});
 await expect(comparison).toContainText('descriptive comparison');
 await expect(comparison).toContainText('3136.00');
 await expect(comparison).toContainText('2.00000');
 await expect(comparison).toContainText('not significance');
});


test('Full factorial runoff experiment displays all arms and verified interaction',async({page})=>{
 test.setTimeout(180000);
 const fixture=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box,mapping
from imagery.store import store_upload
with tempfile.TemporaryDirectory() as directory:
 p=Path(directory)/'factorial-dem.tif'
 yy,xx=np.indices((64,64))
 with rasterio.open(p,'w',driver='GTiff',width=64,height=64,count=1,dtype='float32',
   crs='EPSG:32617',transform=from_origin(500000,4500000,1,1)) as ds:
  ds.write((100.-yy).astype(np.float32),1)
  ds.update_tags(VERTICAL_UNIT='meter',VERTICAL_DATUM='NAVD88')
 meta=store_upload(p,'Factorial runoff DEM.tif')
 geometry=transform_geom('EPSG:32617','EPSG:4326',mapping(box(500004,4499940,500060,4499996)))
 print(json.dumps({'id':meta['id'],'geometry':geometry}))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'}));
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';
 const created=await page.request.post(api+'/projects',{data:{name:'Factorial runoff '+Date.now()}});
 expect(created.status(),await created.text()).toBe(201);
 const project=(await created.json()).id as string;
 const feature=await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Experiment AOI',geometry:fixture.geometry}});
 expect(feature.status(),await feature.text()).toBe(201);
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from(
   'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Survey');
 await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Project feature tree'}).getByRole('button',{name:'Experiment AOI',exact:true}).click();
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(token);
 await panel.getByLabel('Research question').fill('Compare rainfall and curve number in controlled runoff scenarios.');
 await panel.getByLabel('Factorial protocol').selectOption('runoff_factorial');
 await panel.getByRole('button',{name:'Prepare factorial experiment'}).click();
 await expect(panel.getByRole('region',{name:'Scientific design preview'})).toContainText('needs inputs');
 await panel.getByRole('button',{name:'Configure required inputs'}).click();
 await panel.getByLabel('Research DEM').selectOption(fixture.id);
 await panel.getByLabel('Confirm DEM elevations in meters').check();
 await panel.getByRole('button',{name:'Plan',exact:true}).click();
 await panel.getByRole('button',{name:'Recheck and prepare this design'}).click();
 const plan=panel.getByRole('region',{name:'Proposed research plan'});
 await expect(plan.getByRole('heading',{name:'Factorial experiment: runoff factorial'})).toBeVisible();
 const runs=await page.request.get(api+'/projects/'+project+'/research/runs',{headers:{'X-GeoFathom-Admin-Token':token}});
 expect((await runs.json()).runs).toHaveLength(0);
 await plan.getByRole('button',{name:'Approve and execute research'}).click();
 const execution=page.getByRole('region',{name:'Research execution'});
 await expect(execution.getByRole('status')).toHaveText('Research status: completed',{timeout:45000});
 const comparison=execution.getByRole('region',{name:'Factorial experiment comparison'});
 await expect(comparison).toContainText('descriptive comparison');
 await expect(comparison.getByRole('button')).toHaveCount(4);
 await expect(comparison).toContainText('Interaction · difference of differences');
 await expect(comparison).toContainText('No replication-based standard errors');
 await expect(comparison).toContainText('Main effect · rainfall mm');
 await expect(comparison).toContainText('Main effect · curve number');
 const campaign=execution.getByRole('region',{name:'Adaptive scientific campaign'});
 await campaign.getByRole('button',{name:'Review campaign evidence'}).click();
 await expect(campaign.getByRole('status')).toHaveText('next round');
 await expect(campaign).toContainText('Planned jobs: 4/10');
 await expect(campaign).toContainText('Refinement axis: rainfall mm');
 const beforeRound=await page.request.get(api+'/projects/'+project+'/research/runs',{headers:{'X-GeoFathom-Admin-Token':token}});
 expect((await beforeRound.json()).runs).toHaveLength(1);
 await campaign.getByRole('button',{name:'Approve next campaign round'}).click();
 await expect(execution.getByRole('heading',{name:'Adaptive campaign: runoff_factorial'})).toBeVisible();
 await expect(execution.locator('.research-status')).toHaveText('Research status: completed',{timeout:45000});
 await campaign.getByRole('button',{name:'Review campaign evidence'}).click();
 await expect(campaign).toContainText('Planned jobs: 6/10');
 await expect(campaign).toContainText('Midpoint residuals:');
 await expect(execution.getByRole('region',{name:'DAG revision lineage'})).toContainText('Reused checkpoints: factorial_0, factorial_1, factorial_2, factorial_3');
});


test('Temporal fusion cube uses real dated rasters, uncertainty, durable job and downloaded output',async({page})=>{
 test.setTimeout(120000);
 const fixture=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box,mapping
from imagery.store import store_upload
assets=[]
with tempfile.TemporaryDirectory() as directory:
 for i in range(3):
  p=Path(directory)/(str(i)+'.tif')
  with rasterio.open(p,'w',driver='GTiff',width=64,height=64,count=3,dtype='float64',
   crs='EPSG:32617',transform=from_origin(500000,4500000,10,10),nodata=np.nan) as ds:
   ds.write(np.full((64,64),.2),1);ds.write(np.full((64,64),.4+.02*i),2)
   ds.write(np.ones((64,64)),3)
   ds.set_band_unit(1,'reflectance');ds.set_band_unit(2,'reflectance')
  assets.append(store_upload(p,'Temporal fixture '+str(i)))
 geometry=transform_geom('EPSG:32617','EPSG:4326',mapping(box(500040,4499400,500600,4499960)))
 print(json.dumps({'assets':assets,'geometry':geometry}))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'}));
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';
 const created=await page.request.post(api+'/projects',{data:{name:'Temporal fusion '+Date.now()}});expect(created.status()).toBe(201);
 const project=(await created.json()).id;
 const feature=await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Temporal AOI',geometry:fixture.geometry}});expect(feature.status()).toBe(201);
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Survey');
 await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Project feature tree'}).getByRole('button',{name:'Temporal AOI',exact:true}).click();
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(token);await panel.getByRole('button',{name:'Sources',exact:true}).click();
 await panel.getByText('Temporal cube and physical sensor fusion',{exact:true}).click();
 await panel.getByLabel('Cube target grid').selectOption(fixture.assets[0].id);
 await panel.getByLabel('Calibrated sensor series name').fill('Independent analytic optical fixture');
 for(let i=1;i<=3;i++){
  if(i>1)await panel.getByText('Observation '+i,{exact:true}).click();
  await panel.getByLabel('Observation '+i+' date',{exact:true}).fill('2025-01-0'+i);
  for(const role of ['RED','NIR']){
   await panel.getByRole('combobox',{name:`Observation ${i} ${role} asset`,exact:true}).selectOption(fixture.assets[i-1].id);
   await panel.getByLabel(`Observation ${i} ${role} band`,{exact:true}).fill(role==='RED'?'1':'2');
   await panel.getByLabel(`Observation ${i} ${role} standard uncertainty`,{exact:true}).fill('.01');
   await panel.getByLabel(`Observation ${i} ${role} binary QA band (optional)`,{exact:true}).fill('3');
  }
 }
 await panel.getByLabel('Calibration and error evidence').fill('Analytic engineering fixture with known physical input errors and independent acquisition noise.');
 await panel.getByLabel('Confirm physical roles, calibration, temporal validity and error model').check();
 await panel.getByRole('button',{name:'Build temporal fusion cube'}).click();
 const job=panel.getByRole('region',{name:'Temporal fusion job'});
 await expect(job.getByRole('status')).toHaveText('Cube: completed',{timeout:45000});
 const jobs=await page.request.get(api+'/projects/'+project+'/jobs');const row=(await jobs.json()).jobs.find((j:{kind:string})=>j.kind==='fusion_cube');
 const result=await (await page.request.get(api+'/projects/'+project+'/jobs/'+row.id)).json();
 expect(result.result.joint_valid_pixels).toEqual([4096,4096,4096]);expect(result.result.reproducibility.kind).toBe('fusion_cube');
 const downloadEvent=page.waitForEvent('download');await job.getByRole('button',{name:'Download temporal cube'}).click();
 const download=await downloadEvent;expect(download.suggestedFilename()).toBe('temporal-fusion.tif');
 const path=await download.path();expect((await readFile(path!)).subarray(0,2).toString()).toBe('II');
 const register=page.waitForResponse(r=>r.url().endsWith('/jobs/'+row.id+'/imagery')&&r.request().method()==='POST');
 await job.getByRole('button',{name:'Add cube to research sources'}).click();expect((await register).status()).toBe(201);
});


test('Independent calibration uses spatial controls, preserves shared errors and downloads a repeatable raster',async({page})=>{
 test.setTimeout(120000);
 const fixture=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from imagery.store import store_upload
rng=np.random.default_rng(42);rr,cc=np.indices((64,64));x=.5+.25*np.sin(cc/5);y=x+.03+rng.normal(0,.002,x.shape)
m=np.zeros(x.shape);m[:32]=1;m[48:]=2
assets=[]
with tempfile.TemporaryDirectory() as folder:
 for name,z in [('candidate',x),('reference',y),('controls',m)]:
  p=Path(folder)/(name+'.tif')
  with rasterio.open(p,'w',driver='GTiff',height=64,width=64,count=1,dtype='float64',crs='EPSG:32617',transform=from_origin(500000,4500000,10,10),nodata=np.nan) as ds:ds.write(z,1)
  assets.append(store_upload(p,'Calibration '+name))
print(json.dumps(assets))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'}));
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';
 const created=await page.request.post(api+'/projects',{data:{name:'Independent control calibration '+Date.now()}});expect(created.status()).toBe(201);
 const project=(await created.json()).id;
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:1000});await page.goto('/');await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});await panel.getByLabel('Research operator token').fill(token);await panel.getByRole('button',{name:'Sources',exact:true}).click();
 await panel.getByText('Regional preparation and independent calibration',{exact:true}).click();
 for(const [i,label] of ['Calibration candidate raster','Independent reference raster','Spatial control roles raster'].entries())await panel.getByRole('combobox',{name:label,exact:true}).selectOption(fixture[i].id);
 await panel.getByLabel('Candidate random standard uncertainty',{exact:true}).fill('.001');await panel.getByLabel('Reference standard uncertainty',{exact:true}).fill('.002');await panel.getByLabel('Predeclared maximum check RMSE',{exact:true}).fill('.01');
 await panel.getByLabel('Independent calibration dataset ID').fill('browser-independent-control-fixture');await panel.getByLabel('Reference collection and independence evidence').fill('Synthetic engineering controls, separate fit/check blocks; no field-accuracy assertion.');
 await panel.getByLabel('Confirm independent controls, error units and frozen acceptance threshold').check();
 await panel.getByRole('button',{name:'Fit and independently check calibration'}).click();
 const output=panel.getByRole('region',{name:'Fusion preparation job'});await expect(output.getByRole('status')).toHaveText('Calibration: completed',{timeout:45000});
 const jobs=(await (await page.request.get(api+'/projects/'+project+'/jobs')).json()).jobs;
 const job=await (await page.request.get(api+'/projects/'+project+'/jobs/'+jobs.find((j:{kind:string})=>j.kind==='fusion_calibrate').id)).json();
 expect(job.result.model.offset).toBeCloseTo(.03,3);expect(job.result.shared_error_groups).toHaveLength(2);expect(job.result.model.check.rmse).toBeLessThan(.003);
 const downloaded=page.waitForEvent('download');await output.getByRole('button',{name:'Download prepared result'}).click();
 const file=await downloaded;expect(file.suggestedFilename()).toBe('calibrated-observation.tif');expect((await readFile((await file.path())!)).subarray(0,2).toString()).toBe('II');
 const registered=page.waitForResponse(r=>r.url().endsWith('/jobs/'+job.id+'/imagery')&&r.request().method()==='POST');await output.getByRole('button',{name:'Add prepared assets to research sources'}).click();
 const response=await registered;expect(response.status()).toBe(201);expect(JSON.parse((await response.json()).provenance).model_sha256).toBe(job.result.model_sha256);
});


test('Offline workflow matching prepares an explicit plan without a language model or automatic jobs',async({page})=>{
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';
 const created=await page.request.post(api+'/projects',{data:{name:'Offline matching '+Date.now()}});const project=(await created.json()).id;
 await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Offline AOI',geometry:{type:'Polygon',coordinates:[[[-83,40],[-82.999,40],[-82.999,40.001],[-83,40.001],[-83,40]]]}}});
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');await page.getByLabel('Active project').selectOption(project);await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Survey');await page.getByRole('complementary',{name:'Operations'}).getByRole('button',{name:'Offline AOI',exact:true}).click();await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});await panel.getByLabel('Research operator token').fill(token);await panel.getByLabel('Research question').fill('Inspect polygon topology in the selected area.');await panel.getByLabel('Workflow recommendation engine').selectOption('offline');
 const recommendation=page.waitForResponse(r=>r.url().endsWith('/copilot/intent'));await panel.getByRole('button',{name:'Recommend workflow',exact:true}).click();const response=await recommendation;expect(response.status()).toBe(200);expect((await response.json()).planner.mode).toBe('offline_rules_v1');
 expect((await (await page.request.get(api+'/projects/'+project+'/jobs')).json()).jobs).toHaveLength(0);
 await panel.getByRole('button',{name:'Use recommended workflow'}).click();await expect(panel.getByLabel('Research planning mode')).toHaveValue('vector_review');await panel.getByRole('button',{name:'Propose research plan'}).click();
 await expect(panel.getByRole('region',{name:'Proposed research plan'})).toBeVisible();expect((await (await page.request.get(api+'/projects/'+project+'/jobs')).json()).jobs).toHaveLength(0);
});


test('Offline storm scenario executes its approved rainfall timeline and verifies every recorded water budget',async({page})=>{
 test.setTimeout(120000);
 const asset=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from imagery.store import store_upload
with tempfile.TemporaryDirectory() as folder:
 p=Path(folder)/'storm-dem.tif'
 with rasterio.open(p,'w',driver='GTiff',width=64,height=64,count=1,dtype='float64',crs='EPSG:32617',transform=from_origin(500000,4500000,1,1)) as ds:ds.write(np.zeros((64,64)),1);ds.set_band_unit(1,'m')
 print(json.dumps(store_upload(p,'Storm flat DEM')))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'}));
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';const created=await page.request.post(api+'/projects',{data:{name:'Storm timing '+Date.now()}});const project=(await created.json()).id;
 const geometry=JSON.parse(execFileSync('python',['-c',"import json; from rasterio.warp import transform_geom; print(json.dumps(transform_geom('EPSG:32617','EPSG:4326',{'type':'Polygon','coordinates':[[[500004,4499940],[500060,4499940],[500060,4499996],[500004,4499996],[500004,4499940]]]})))"],{encoding:'utf8'}));
 await page.request.post(api+'/projects/'+project+'/features',{data:{name:'Storm AOI',geometry}});await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:1000});await page.goto('/');await page.getByLabel('Active project').selectOption(project);await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);await activateWorkspaceModule(page,'Survey');await page.getByRole('complementary',{name:'Operations'}).getByRole('button',{name:'Storm AOI',exact:true}).click();await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});await panel.getByLabel('Research operator token').fill(token);await panel.getByRole('button',{name:'Sources',exact:true}).click();await panel.getByLabel('Research DEM').selectOption(asset.id);await panel.getByLabel('Confirm DEM elevations in meters').check();await panel.getByRole('button',{name:'Plan',exact:true}).click();await panel.getByText('Offline storm scenario',{exact:true}).click();
 await panel.getByLabel('Event rainfall (mm)').fill('100');await panel.getByLabel('Event curve number').fill('100');await panel.getByLabel('Storm duration (seconds)').fill('100');await panel.getByLabel('Storm numerical steps').fill('20');await panel.getByLabel('Equal-duration rainfall weights').fill('0,1');await panel.getByRole('button',{name:'Prepare storm scenario for review'}).click();
 const plan=panel.getByRole('region',{name:'Proposed research plan'});await expect(plan).toBeVisible();await expect(plan.locator('pre').first()).toContainText('cumulative_scs');await plan.getByRole('button',{name:'Approve and execute research'}).click();
 const result=page.getByRole('complementary',{name:'Results monitor'}).getByRole('region',{name:'Research execution'});await expect(result.getByRole('status')).toHaveText('Research status: completed',{timeout:45000});
 const jobs=(await (await page.request.get(api+'/projects/'+project+'/jobs')).json()).jobs;const job=await (await page.request.get(api+'/projects/'+project+'/jobs/'+jobs.find((j:{kind:string})=>j.kind==='research_terrain').id)).json();
 expect(job.result.runoff_timing).toBe('cumulative_scs');expect(job.result.mass_residual_m3).toBeLessThan(1e-8);expect(job.result.water_budget_timeseries.filter((r:{time_s:number})=>r.time_s<=50).every((r:{stored_volume_m3:number})=>r.stored_volume_m3===0)).toBe(true);
});

test('Illustrated terrain research downloads six native scientific figures and Markdown through the browser',async({page})=>{
 test.setTimeout(180000);
 const fixture=JSON.parse(execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box,mapping
from imagery.store import store_upload
with tempfile.TemporaryDirectory() as directory:
 p=Path(directory)/'illustrated-dem.tif'
 yy,xx=np.indices((64,64))
 with rasterio.open(p,'w',driver='GTiff',width=64,height=64,count=1,dtype='float32',
   crs='EPSG:32617',transform=from_origin(500000,4500000,10,10),nodata=-9999) as ds:
  ds.write((100+.25*xx+.1*yy+.002*xx*yy).astype(np.float32),1)
  ds.update_tags(VERTICAL_DATUM='NAVD88',VERTICAL_UNIT='meter')
 asset=store_upload(p,'Illustrated terrain reference DEM.tif')
 geometry=transform_geom('EPSG:32617','EPSG:4326',mapping(box(500040,4499400,500600,4499960)))
 print(json.dumps({'id':asset['id'],'geometry':geometry}))
`],{cwd:resolve('..'),env:{...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'},encoding:'utf8'}));
 const api='http://127.0.0.1:8000',token=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'building-browser-admin';
 const headers={'X-GeoFathom-Admin-Token':token};
 const created=await page.request.post(api+'/projects',{data:{name:'Illustrated native terrain '+Date.now()}});
 expect(created.status(),await created.text()).toBe(201);
 const project=(await created.json()).id as string;
 const context={area:fixture.geometry,dem_id:fixture.id,dem_meters_confirmed:true};
 const question='Render six verified terrain research figures and a Markdown report.';
 const plan={title:'Illustrated native terrain',steps:[{id:'morph',tool:'terrain_morphology'},{id:'scales',tool:'terrain_multiscale'}],
   figures:['elevation_map','slope_map','elevation_distribution','slope_distribution','aspect_rose','multiscale_comparison'].map(kind=>({kind,source_step:kind==='multiscale_comparison'?'scales':'morph'}))};
 // A reviewed structured fixture isolates browser and renderer qualification from a live model.
 const root=api+'/projects/'+project+'/research';
 const prepared=await page.request.post(root+'/design/assess',{headers,data:{question,context,plan,prepare:true}});
 expect(prepared.status(),await prepared.text()).toBe(200);
 const proposal=(await prepared.json()).proposal;
 expect(proposal).toBeTruthy();
 const approved=await page.request.post(root+'/runs',{headers,data:{question,context,plan:proposal.plan,plan_sha256:proposal.plan_sha256,autonomous:true}});
 expect(approved.status(),await approved.text()).toBe(201);
 const run=(await approved.json()).id as string;
 await page.route('**/tile.openstreetmap.org/**',r=>r.fulfill({contentType:'image/png',body:Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=','base64')}));
 await page.setViewportSize({width:1600,height:900});await page.goto('/');
 await page.getByLabel('Active project').selectOption(project);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',project);
 await activateWorkspaceModule(page,'Assistant');await page.getByText('Research Agent',{exact:true}).click();
 const panel=page.getByRole('region',{name:'Research agent',exact:true});
 await panel.getByLabel('Research operator token').fill(token);
 await panel.getByRole('button',{name:'History',exact:true}).click();
 await panel.getByRole('button',{name:'Load previous research runs'}).click();
 await panel.getByLabel('Saved research run').selectOption(run);
 const execution=page.getByRole('complementary',{name:'Results monitor'}).getByRole('region',{name:'Research execution'});
 await expect(execution.getByRole('status')).toHaveText('Research status: completed',{timeout:90000});
 await execution.getByRole('button',{name:'Export',exact:true}).click();
 await expect(execution.getByText(/includes the illustrated Markdown report/)).toBeVisible();
 const downloadEvent=page.waitForEvent('download',{timeout:90000});
 await execution.getByRole('button',{name:'Download reproducibility bundle'}).click();
 const download=await downloadEvent;
 expect(download.suggestedFilename()).toMatch(/^research-.*\.zip$/);
 const archive=await download.path();expect(archive).not.toBeNull();
 const result=JSON.parse(execFileSync('python',['-c',`
import hashlib,json,sys,zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
 receipts=json.loads(z.read('figures/receipts.json'))
 manifest=json.loads(z.read('manifest.json'))
 md=z.read('report.md').decode()
 print(json.dumps({'count':len(receipts),'links':all(r['png'] in md for r in receipts),
 'manifest':all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items()),
 'png':all(z.read(r['png']).startswith(bytes([137,80,78,71,13,10,26,10])) for r in receipts),
 'svg':all(b'<svg' in z.read(r['svg']) for r in receipts)}))
`,archive!],{encoding:'utf8'}));
 expect(result).toEqual({count:6,links:true,manifest:true,png:true,svg:true});
});
