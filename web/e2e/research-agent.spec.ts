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
 await panel.getByLabel('Research question').fill('Measure the selected polygon and review project topology.');
 await panel.getByLabel('Research planning mode').selectOption('vector_review');
 await panel.getByRole('button',{name:'Propose research plan'}).click();
 const plan=panel.getByRole('region',{name:'Proposed research plan'});
 await expect(plan.getByRole('heading',{name:'Project vector review'})).toBeVisible();
 await expect(plan.getByText('area · measure',{exact:true})).toBeVisible();
 await expect(plan.getByText('statistics · spatial_statistics',{exact:true})).toBeVisible();
 await plan.getByRole('button',{name:'Approve and execute research'}).click();
 const execution=page.getByRole('complementary',{name:'Results monitor'}).getByRole('region',{name:'Research execution'});
 await expect(execution).toBeVisible();
 expect(await page.getByRole('complementary',{name:'Operations'}).getByRole('region',{name:'Research execution'}).count()).toBe(0);
 await expect(execution.getByRole('status')).toHaveText('Research status: completed',{timeout:45000});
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
 expect(document.sections.find((s:{step:string})=>s.step==='area').metrics.area_m2).toBeGreaterThan(9000);
 expect(document.sections.find((s:{step:string})=>s.step==='features').metrics.matching_features).toBe(1);
 expect(document.report_sha256).toMatch(/^[0-9a-f]{64}$/);
});
