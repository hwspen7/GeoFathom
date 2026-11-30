import {test,expect} from './coverage-fixture';
import {activateWorkspaceModule} from './workspace-ui';
import {readFile} from 'node:fs/promises';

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
