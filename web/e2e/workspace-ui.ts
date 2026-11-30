/** Open the transient project/search drawer only when needed by a UI test.
 * Project switching and the searchable object tree stay visible outside it.
 */
import {expect,type Page,type Locator} from '@playwright/test';

/** Follow the rendered navigation at both desktop and compact widths. */
export async function activateWorkspaceModule(page:Page,name:string){
 const navigation=page.getByRole('navigation',{name:'Workspace tools'});
 await expect(navigation).toBeVisible();
 const compact=navigation.getByLabel('Workspace module',{exact:true});
 if(await compact.isVisible())await compact.selectOption({label:name});
 else await navigation.getByRole('button',{name,exact:true}).click();
 await expectWorkspaceModule(page,name);
}

/** A selected option is only an intent until the workspace fetch has
 * committed in App. Wait for the actual project owning the keyed GeoAI
 * panel before interacting with its controls, which otherwise can remount. */
export async function activateProjectRaster(page:Page,projectId:string){
 await expect(page.getByLabel('Active project').locator('option[value="'+projectId+'"]')).toHaveCount(1);
 await page.getByLabel('Active project').selectOption(projectId);
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',projectId);
 await activateWorkspaceModule(page,'Raster');
 await expect(page.locator('#tools-raster')).toHaveAttribute('data-project-id',projectId);
}

export async function expectWorkspaceModule(page:Page,name:string){
 const navigation=page.getByRole('navigation',{name:'Workspace tools'});
 const compact=navigation.getByLabel('Workspace module',{exact:true});
 if(await compact.isVisible())await expect(compact.locator('option:checked')).toHaveText(name);
 else await expect(navigation.getByRole('button',{name,exact:true})).toHaveAttribute('aria-pressed','true');
}
export async function openProjectDrawer(page:Page,tab:'project'|'layers'|'search'='project',expanded=false){
 const drawer=page.getByLabel('Project and layers',{exact:true});
 if(!(await drawer.isVisible())){
   const menu=page.locator('.gis-workspace-menu > summary');
   if(!(await page.locator('.gis-workspace-menu[open]').count()))await menu.click();
   await page.locator('.gis-workspace-menu button').filter({hasText:'Project / Layers'}).click();
   await menu.click();
 }
 await drawer.getByRole('tab',{name:tab==='project'?'Project':tab==='layers'?'Layers':'Search',exact:true}).click();
 if(expanded&&await page.getByRole('button',{name:'Open full project view',exact:true}).isVisible())
   await page.getByRole('button',{name:'Open full project view',exact:true}).click();
}

export async function closeProjectDrawer(page:Page){
 const drawer=page.getByLabel('Project and layers',{exact:true});
 if(!(await drawer.isVisible()))return;
 const closeExpanded=page.getByRole('button',{name:'Close full project view',exact:true});
 if(await closeExpanded.isVisible())await closeExpanded.click();
 const menu=page.locator('.gis-workspace-menu > summary');
 if(!(await page.locator('.gis-workspace-menu[open]').count()))await menu.click();
 await page.locator('.gis-workspace-menu button').filter({hasText:'Project / Layers'}).click();
 await menu.click();
}

export async function openFileMenu(page:Page){
 const panel=page.locator('.gis-file-menu');
 if(!(await page.locator('.gis-file-menu[open]').count()))await panel.locator('summary').click();
}

/** Traverse the real parameter/catalog pager. Do not force an inert control. */
export async function revealTerrainControl(page:Page,control:Locator){
 const panel=page.locator('#tools-terrain .terrain-control-page:not([hidden])');
 const previous=panel.getByRole('button',{name:'Previous terrain page'});
 const next=panel.getByRole('button',{name:'Next terrain page'});
 if(await control.isVisible())return;
 for(let i=0;i<30&&await previous.isVisible()&&await previous.isEnabled();i++)await previous.click();
 for(let i=0;i<30;i++){
   if(await control.isVisible())return;
   if(!await next.isVisible()||!await next.isEnabled())break;
   await next.click();
 }
 await expect(control).toBeVisible();
}
export async function terrainReview(page:Page,tab:'Overview'|'Figures'|'Data'){
 const dialog=page.getByRole('dialog',{name:'Terrain result review'});
 if(!await dialog.isVisible())await page.getByRole('button',{name:'Review',exact:true}).click();
 await dialog.getByRole('tab',{name:tab,exact:true}).click();
 return dialog;
}
export async function closeTerrainReview(page:Page){
 const dialog=page.getByRole('dialog',{name:'Terrain result review'});
 if(await dialog.isVisible())await dialog.getByRole('button',{name:'Close review'}).click();
}
