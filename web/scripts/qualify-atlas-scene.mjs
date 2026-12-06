import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { chromium } from '@playwright/test';
const browser = await chromium.launch({headless:true});
try {
  const page = await browser.newPage({viewport:{width:1100,height:850}});
  const errors=[],remote=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(/^https?:/.test(r.url()))remote.push(r.url())});
  await page.goto(pathToFileURL(resolve(process.argv[2])).href);
  await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('Elevation'));
  const before=await page.locator('canvas').evaluate(c=>c.toDataURL());
  await page.locator('#az').fill('75');
  const rotated=await page.locator('canvas').evaluate(c=>c.toDataURL());
  assert.notEqual(before,rotated,'rotation must change rendered pixels');
  await page.locator('#zoom').fill('145');
  assert.notEqual(rotated,await page.locator('canvas').evaluate(c=>c.toDataURL()),'zoom must change pixels');
  await page.locator('#field').selectOption({label:'Optical index (index)'});
  assert.match(await page.locator('#legend').textContent(),/Optical index/);
  await page.locator('#reset').click();
  assert.equal(await page.locator('#az').inputValue(),'-45');
  assert.equal(await page.locator('#zoom').inputValue(),'100');
  assert.deepEqual(errors,[]);assert.deepEqual(remote,[]);
  console.log('OFFLINE SCIENTIFIC SCENE: PASS');
} finally {await browser.close()}
