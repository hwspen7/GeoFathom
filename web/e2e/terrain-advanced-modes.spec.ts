import {activateWorkspaceModule,revealTerrainControl,terrainReview,closeTerrainReview} from './workspace-ui';
/** Real-browser acceptance for previously unexercised Terrain analysis modes.
 *
 * Uses a small georeferenced DEM in the same file store as the API. No result,
 * error or response body is faked; mode validation and numerical outputs are
 * checked through the same controls used by an analyst.
 */
import {test,expect} from './coverage-fixture';
import {execFileSync} from 'node:child_process';
import {resolve} from 'node:path';
import {readFile} from 'node:fs/promises';

const API='http://127.0.0.1:8000';
const png=Buffer.from(
 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/ZecAAAAASUVORK5CYII=',
 'base64',
);

async function setup(page:import('@playwright/test').Page){
 const result=execFileSync('python',['-c',`
import json,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
from imagery.store import store_upload
with tempfile.TemporaryDirectory() as directory:
 root=Path(directory)
 original=np.full((24,24),120,dtype=np.float32)
 yy,xx=np.indices((24,24))
 original+=xx*.5+yy*.2
 metadata=[]
 for index,delta in enumerate([0,-2]):
  p=root/('advanced-fixture-'+str(index)+'.tif')
  with rasterio.open(p,'w',driver='GTiff',width=24,height=24,count=1,
      dtype='float32',crs='EPSG:32617',
      transform=from_origin(500000,4500000,10,10),nodata=-9999) as ds:
   ds.write(original+delta,1)
   ds.update_tags(VERTICAL_DATUM='NAVD88')
  metadata.append(store_upload(p,'Advanced terrain reference '+str(index)+'.tif')['id'])
 convert=Transformer.from_crs('EPSG:32617','EPSG:4326',always_xy=True)
 ring=[convert.transform(x,y) for x,y in [
  (500020,4499980),(500220,4499980),(500220,4499780),
  (500020,4499780),(500020,4499980)]]
 a=convert.transform(500055,4499945)
 b=convert.transform(500165,4499855)
 print(json.dumps({'ids':metadata,'polygon':{'type':'Polygon','coordinates':[ring]},
                   'start':a,'end':b}))
`],{cwd:resolve('..'),env:{
  ...process.env,GEOFATHOM_IMAGERY_DIR:resolve('..',process.env.GEOFATHOM_E2E_DATABASE_PATH||'data/e2e-geofathom.sqlite')+'.imagery'
 },encoding:'utf8'});
 const fixture=JSON.parse(result) as {
  ids:string[];polygon:GeoJSON.Polygon;start:number[];end:number[]
 };
 const project=await page.request.post(API+'/projects',{
  data:{name:'Advanced Terrain workbench '+Date.now()+Math.random()},
 });
 expect(project.status(),await project.text()).toBe(201);
 const id=(await project.json()).id as string;
 const feature=await page.request.post(API+'/projects/'+id+'/features',{
  data:{name:'Advanced terrain study area',source:'Numerical fixture',geometry:fixture.polygon},
 });
 expect(feature.status(),await feature.text()).toBe(201);
 await page.route('**/tile.openstreetmap.org/**',route=>
  route.fulfill({contentType:'image/png',body:png}));
 await page.goto('/');
 await page.getByLabel('Active project').selectOption(id);
 await activateWorkspaceModule(page,'Terrain');
 await page.getByLabel('DEM elevation layer').selectOption(fixture.ids[0]);
 await page.getByLabel('Confirm DEM meter elevations').check();
 await expect(page.getByRole('complementary',{name:'Operations'}).locator('.workspace-objects')).toBeVisible();
 await page.getByRole('complementary',{name:'Operations'}).locator('.workspace-objects').getByRole('button',{name:'Advanced terrain study area',exact:true}).click();
 await expect(page.getByLabel('DEM fetch area')).toHaveValue('selection');
 return fixture;
}

test('advanced surface families retain distinct real results and scientific exports',async({page})=>{
 test.setTimeout(180000);
 const fixture=await setup(page);
 const tools=page.getByLabel('Terrain tools',{exact:true});
 const run=page.getByRole('button',{name:'Run terrain operation'});
 const select=async(group:string,title:string,expectEnabled=true)=>{
  await closeTerrainReview(page);
  await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
  await page.getByLabel('Terrain tool group').selectOption(group);
  await revealTerrainControl(page,tools.getByRole('button',{name:title,exact:true}));
  await tools.getByRole('button',{name:title,exact:true}).click();
  // Tools needing additional inputs must stay disabled until their prerequisites are valid.
  if(expectEnabled) await expect(run).toBeEnabled();
  else await expect(run).toBeDisabled();
 };
 let completedRuns=0;
 const execute=async(title:string)=>{
  const response=page.waitForResponse(r=>r.url().endsWith('/terrain/advanced')&&r.request().method()==='POST');
  await run.click();
  expect((await response).status()).toBe(200);
  const summary=page.getByLabel('Results monitor').getByRole('region',{name:'Terrain results'});
  await expect(summary.getByRole('heading',{name:title,exact:true})).toBeVisible();
  completedRuns++;
  const review=await terrainReview(page,'Data');
  const manager=review.getByLabel('Terrain output layers').locator('.terrain-layer-manager');
  await expect(manager.locator('summary')).toHaveText('Layers · '+completedRuns);
  if(await manager.getAttribute('open')===null)await manager.locator('summary').click();
  await expect(manager.locator('.scratch-row.active > button[title]').filter({hasText:title})).toBeVisible();
  await closeTerrainReview(page);
 };
 for(const name of [
  'Elevation map','Aspect map','Ruggedness (TRI)','Position (TPI)',
  'Curvature (Laplacian)','Plan curvature','Profile curvature',
 ]){
  await select('Surface',name);
  await execute(name);
  await terrainReview(page,'Figures');
  await expect(page.getByAltText('Derived terrain raster')).toBeVisible();
 }
 await select('Surface','DEM difference',false);
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,page.getByLabel('Reference comparison DEM'));
 await page.getByLabel('Reference comparison DEM').selectOption(fixture.ids[1]);
 await expect(run).toBeEnabled();
 await execute('DEM difference');
 await terrainReview(page,'Data');
 await page.getByLabel('Terrain run provenance').locator('summary').click();
 await expect(page.getByLabel('Terrain run provenance')).toContainText('Reference DEM:');
 await terrainReview(page,'Overview');
 await expect(page.getByRole('dialog',{name:'Terrain result review'})).toContainText('Mean elevation difference');
 for(const name of ['Flow direction','Flow accumulation']){
  await select('Hydrology',name);
  await execute(name);
 }
 await select('Hydrology','Drainage network');
 await revealTerrainControl(page,page.getByLabel('Condition drainage DEM'));
 await page.getByLabel('Condition drainage DEM').uncheck();
 const threshold=page.getByLabel('Minimum upstream cells');
 await revealTerrainControl(page,threshold);
 await threshold.fill('0');
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,threshold);
 await threshold.fill('2');
 await expect(run).toBeEnabled();
 await execute('Drainage network');
 await select('Engineering','Cut / fill map');
 await revealTerrainControl(page,page.getByLabel('Reference elevation'));
 await page.getByLabel('Reference elevation').fill('110');
 await execute('Cut / fill map');
 await select('Engineering','Site suitability');
 await revealTerrainControl(page,page.getByLabel('Maximum slope (°)'));
 await page.getByLabel('Maximum slope (°)').fill('-1');
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,page.getByLabel('Maximum slope (°)'));
 await page.getByLabel('Maximum slope (°)').fill('45');
 await revealTerrainControl(page,page.getByLabel('Min elevation (m)'));
 await page.getByLabel('Min elevation (m)').fill('150');
 await revealTerrainControl(page,page.getByLabel('Max elevation (m)'));
 await page.getByLabel('Max elevation (m)').fill('100');
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,page.getByLabel('Min elevation (m)'));
 await page.getByLabel('Min elevation (m)').fill('90');
 await revealTerrainControl(page,page.getByLabel('Max elevation (m)'));
 await page.getByLabel('Max elevation (m)').fill('200');
 await expect(run).toBeEnabled();
 await execute('Site suitability');
 await select('Engineering','Least-cost route',false);
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,page.getByLabel('Terrain origin longitude'));
 await page.getByLabel('Terrain origin longitude').fill(String(fixture.start[0]));
 await revealTerrainControl(page,page.getByLabel('Terrain origin latitude'));
 await page.getByLabel('Terrain origin latitude').fill(String(fixture.start[1]));
 await revealTerrainControl(page,page.getByLabel('Route end longitude'));
 await page.getByLabel('Route end longitude').fill(String(fixture.end[0]));
 await revealTerrainControl(page,page.getByLabel('Route end latitude'));
 await page.getByLabel('Route end latitude').fill(String(fixture.end[1]));
 await expect(run).toBeEnabled();
 await execute('Least-cost route');
 await terrainReview(page,'Overview');
 await expect(page.getByRole('dialog',{name:'Terrain result review'})).toContainText(/route length/i);
 await closeTerrainReview(page);
 // Terrain file actions are portaled into the Export workspace, not Review.
 await activateWorkspaceModule(page,'Export');
 const exportButton=page.locator('#tools-export').getByRole('button',{name:'Terrain result JSON',exact:true});
 await expect(exportButton).toBeVisible();
 const exportEvent=page.waitForEvent('download');
 await exportButton.click();
 const exported=await exportEvent;
 expect(exported.suggestedFilename()).toMatch(/terrain-least_cost.*geojson/);
 const exportedJson=JSON.parse(await readFile(await exported.path(),'utf8'));
 expect(exportedJson.type).toBe('FeatureCollection');
 expect(exportedJson.features.length).toBeGreaterThan(0);
 expect(exportedJson.geofathom_run.schema).toBe('geofathom.terrain-run.v2');
 expect(exportedJson.geofathom_run.geometry.type).toBe('Polygon');
 expect(exportedJson.geofathom_run.source.sha256).toMatch(/^[a-f0-9]{64}$/);
 expect(exportedJson.geofathom_run.parameters.max_slope_deg).toBe(45);
 expect(exportedJson.geofathom_metrics.route_length_m).toBeGreaterThan(0);
});

test('invalid terrain inputs are blocked and DEM resampling uses real configured options',async({page})=>{
 test.setTimeout(120000);
 const fixture=await setup(page);
 const tool=page.getByLabel('Terrain tools',{exact:true});
 const run=page.getByRole('button',{name:'Run terrain operation'});
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await revealTerrainControl(page,tool.getByRole('button',{name:'Contours',exact:true}));
 await tool.getByRole('button',{name:'Contours',exact:true}).click();
 await revealTerrainControl(page,page.getByLabel('Contour interval'));
 await page.getByLabel('Contour interval').fill('-1');
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,page.getByLabel('Contour interval'));
 await page.getByLabel('Contour interval').fill('5');
 await expect(run).toBeEnabled();
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await page.getByLabel('Terrain tool group').selectOption('Surface');
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await revealTerrainControl(page,tool.getByRole('button',{name:'Hillshade',exact:true}));
 await tool.getByRole('button',{name:'Hillshade',exact:true}).click();
 const azimuth=page.getByLabel('Sun azimuth (°)');
 await revealTerrainControl(page,azimuth);
 await azimuth.fill('361');
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,azimuth);
 await azimuth.fill('315');
 await expect(run).toBeEnabled();
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await page.getByLabel('Terrain tool group').selectOption('Quick');
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await revealTerrainControl(page,tool.getByRole('button',{name:'Viewshed',exact:true}));
 await tool.getByRole('button',{name:'Viewshed',exact:true}).click();
 await revealTerrainControl(page,page.getByRole('button',{name:'Area center',exact:true}));
 await page.getByRole('button',{name:'Area center',exact:true}).click();
 const refraction=page.getByLabel('Terrain refraction coefficient');
 await revealTerrainControl(page,refraction);
 await refraction.fill('0.8');
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,refraction);
 await refraction.fill('0.13');
 await expect(run).toBeEnabled();
 await revealTerrainControl(page,page.getByLabel('Consider Earth curvature'));
 await page.getByLabel('Consider Earth curvature').uncheck();
 await expect(page.getByLabel('Terrain refraction coefficient')).toHaveCount(0);
 await expect(run).toBeEnabled();

 await page.getByRole('button',{name:'Process DEM',exact:true}).click();
 await revealTerrainControl(page,page.getByLabel('DEM processing operation'));
 await page.getByLabel('DEM processing operation').selectOption('mosaic');
 await revealTerrainControl(page,page.getByRole('button',{name:'Create processed DEM',exact:true}));
 await expect(page.getByRole('button',{name:'Create processed DEM',exact:true})).toBeDisabled();
 await revealTerrainControl(page,page.getByLabel('DEM mosaic second source'));
 await page.getByLabel('DEM mosaic second source').selectOption(fixture.ids[1]);
 await revealTerrainControl(page,page.getByLabel('DEM processing operation'));
 await page.getByLabel('DEM processing operation').selectOption('resample');
 await revealTerrainControl(page,page.getByLabel('DEM processing sampling'));
 await page.getByLabel('DEM processing sampling').selectOption('average');
 const spacing=page.getByLabel('DEM processing resolution');
 await revealTerrainControl(page,spacing);
 await spacing.fill('50000');
 await revealTerrainControl(page,page.getByRole('button',{name:'Create processed DEM',exact:true}));
 await page.getByRole('button',{name:'Create processed DEM',exact:true}).click();
 await expect(page.getByRole('alert')).toContainText('1–1,000 m');
 await revealTerrainControl(page,spacing);
 await spacing.fill('20');
 const capabilities=await page.request.get(API+'/capabilities');
 expect(capabilities.ok()).toBeTruthy();
 const protectedImport=(await capabilities.json()).local_raster_import===false;
 const operatorToken=process.env.GEOFATHOM_MODEL_ADMIN_TOKEN||'';
 const prepareResponse=()=>page.waitForResponse(r=>r.url().endsWith('/terrain/dem/prepare')&&r.request().method()==='POST');
 const create=page.getByRole('button',{name:'Create processed DEM',exact:true});
 if(protectedImport){
   // Verify the actual server permission boundary, then use the configured
   // CI operator credential. Never enable unauthenticated DEM imports.
   expect(operatorToken,'Protected DEM preparation requires the CI operator token').not.toBe('');
   await revealTerrainControl(page,create);
   const deniedRequest=prepareResponse();
   await create.click();
   const denied=await deniedRequest;
   expect(denied.status(),await denied.text()).toBe(403);
   await expect(page.getByRole('alert')).toContainText('DEM access denied');
   await expect(page.getByLabel('DEM elevation layer')).toHaveValue(fixture.ids[0]);
   const access=page.getByLabel('DEM import token');
   await page.getByRole('button',{name:'Get DEM',exact:true}).click();
   await revealTerrainControl(page,access);
   await access.fill(operatorToken);
   await page.getByRole('button',{name:'Process DEM',exact:true}).click();
 }
 await revealTerrainControl(page,create);
 const pending=prepareResponse();
 await create.click();
 const response=await pending;
 expect(response.status(),await response.text()).toBe(201);
 const prepared=await response.json();
 expect(prepared).toMatchObject({operation:'resample',resolution_m:20,asset:{width:12,height:12}});
 expect(prepared.asset.id).not.toBe(fixture.ids[0]);
 expect(prepared.valid_cells).toBeGreaterThan(0);
 await expect(page.getByLabel('DEM elevation layer')).toHaveValue(prepared.asset.id,{timeout:25000});
 const processedId=prepared.asset.id;
 const catalog=await page.request.get(API+'/imagery');
 expect(catalog.ok()).toBeTruthy();
 const processed=(await catalog.json()).images.find((asset:{id:string})=>asset.id===processedId);
 expect(processed).toMatchObject({width:12,height:12});
});


test('3D DEM remains inspectable using the CPU preview if WebGL2 is unavailable',async({page})=>{
 test.setTimeout(60000);
 // Disable WebGL only for the dedicated terrain surface canvas. MapLibre
 // retains its independent accelerated map context and normal click handling.
 await page.addInitScript(()=>{
  const original=HTMLCanvasElement.prototype.getContext;
  Object.defineProperty(HTMLCanvasElement.prototype,'getContext',{
   configurable:true,
   value:function(this:HTMLCanvasElement,kind:string,...options:unknown[]){
    if(kind==='webgl2'&&this.getAttribute('aria-label')==='Interactive 3D terrain preview')
      return null;
    return Reflect.apply(original,this,[kind,...options]);
   },
  });
 });
 await setup(page);
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await page.getByLabel('Terrain tools',{exact:true}).getByRole('button',{name:'3D terrain',exact:true}).click();
 await page.getByRole('button',{name:'Run terrain operation'}).click();
 await terrainReview(page,'Figures');
 await expect(page.getByText('WebGL2 unavailable · CPU preview')).toBeVisible();
 const canvas=page.getByLabel('Interactive 3D terrain preview');
 await expect(canvas).toBeVisible();
 await expect(canvas).toHaveAttribute('data-renderer','canvas2d');
 // Require real CPU-drawn terrain pixels, not only the fallback notice.
 await expect.poll(()=>canvas.evaluate(node=>{
  const element=node as HTMLCanvasElement,context=element.getContext('2d');
  if(!context)return false;
  const data=context.getImageData(0,0,element.width,element.height).data;
  for(let i=0;i<data.length;i+=4)
   if(data[i+3]>0&&(data[i]!==237||data[i+1]!==242||data[i+2]!==245))return true;
  return false;
 })).toBe(true);
 const exaggeration=page.getByLabel('Terrain vertical exaggeration');
 await expect(exaggeration).toHaveValue('1');
 await exaggeration.focus();
 await exaggeration.press('ArrowRight');
 await expect(exaggeration).toHaveValue('1.5');
 const bbox=(await canvas.boundingBox())!;
 await page.mouse.move(bbox.x+30,bbox.y+30);
 await page.mouse.down();
 await page.mouse.move(bbox.x+80,bbox.y+60,{steps:5});
 await page.mouse.up();
 await page.getByRole('button',{name:'Reset view'}).click();
 await expect(exaggeration).toHaveValue('1');
});


test('shared Onshape-style command search and newly exposed Terrain tools',async({page})=>{
 test.setTimeout(120000);
 const fixture=await setup(page);
 await expect(page.getByRole('region',{name:'Project feature tree'})).toBeVisible();
 const filter=page.getByRole('searchbox',{name:'Filter project features'});
 await filter.fill('not-the-fixture');
 await expect(page.getByLabel('Project feature tree')
   .getByRole('button',{name:/Advanced terrain study area/})).toHaveCount(0);
 await filter.fill('Advanced terrain');
 await expect(page.getByLabel('Project feature tree')
   .getByRole('button',{name:/Advanced terrain study area/})).toBeVisible();
  await page.keyboard.press('Control+k');
 const dialog=page.getByRole('dialog',{name:'Workspace commands'});
 await expect(dialog).toBeVisible();
 await dialog.getByRole('searchbox',{name:'Search workspace commands'}).fill('fit selected');
 await expect(dialog.getByRole('button',{name:/Fit selected area/})).toBeVisible();
 await page.keyboard.press('Escape');
 await expect(dialog).toHaveCount(0);
 const shelf=page.getByLabel('Terrain tools',{exact:true});
 const run=page.getByRole('button',{name:'Run terrain operation'});
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await page.getByLabel('Find terrain tool').fill('MFD');
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await revealTerrainControl(page,shelf.getByRole('button',{name:'MFD accumulation',exact:true}));
 await shelf.getByRole('button',{name:'MFD accumulation',exact:true}).click();
 await expect(run).toBeEnabled();
 await run.click();
 await expect(page.getByLabel('Terrain results')).toContainText('MFD slope exponent',{timeout:25000});
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await page.getByLabel('Find terrain tool').fill('Strahler');
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await revealTerrainControl(page,shelf.getByRole('button',{name:'Stream order (Strahler)',exact:true}));
 await shelf.getByRole('button',{name:'Stream order (Strahler)',exact:true}).click();
 await revealTerrainControl(page,page.getByLabel('Minimum upstream cells'));
 await page.getByLabel('Minimum upstream cells').fill('2');
 await expect(run).toBeEnabled();
 await run.click();
 await expect(page.getByLabel('Terrain results')).toContainText('Maximum Strahler order',{timeout:25000});
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await page.getByLabel('Find terrain tool').fill('Multi-observer');
 await page.getByRole('button',{name:'Browse terrain tools',exact:true}).click();
 await revealTerrainControl(page,shelf.getByRole('button',{name:'Multi-observer viewshed',exact:true}));
 await shelf.getByRole('button',{name:'Multi-observer viewshed',exact:true}).click();
 await expect(run).toBeDisabled();
 await revealTerrainControl(page,page.getByLabel('Observer 1 longitude'));
 await page.getByLabel('Observer 1 longitude').fill(String(fixture.start[0]));
 await revealTerrainControl(page,page.getByLabel('Observer 1 latitude'));
 await page.getByLabel('Observer 1 latitude').fill(String(fixture.start[1]));
 await revealTerrainControl(page,page.getByLabel('Observer 2 longitude'));
 await page.getByLabel('Observer 2 longitude').fill(String(fixture.end[0]));
 await revealTerrainControl(page,page.getByLabel('Observer 2 latitude'));
 await page.getByLabel('Observer 2 latitude').fill(String(fixture.end[1]));
 await expect(run).toBeEnabled();
 await run.click();
 await expect(page.getByLabel('Terrain results')).toContainText('Visible from all observers',{timeout:25000});
});
