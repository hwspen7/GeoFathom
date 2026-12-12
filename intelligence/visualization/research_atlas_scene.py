"""Self-contained offline scientific scene with a bounded, verified display mesh."""

import json
from hashlib import sha256
import numpy as np
from .research_atlas import _digest, SpatialSupportError
from .research_atlas_composition import mesh_faces
from .research_atlas_collection import display_align


def scene_payload(terrain, optical=None):
    z = terrain.values
    grid = terrain.grid
    faces, stride = mesh_faces(z, grid, max_faces=12000)
    center = (faces.min(axis=(0, 1)) + faces.max(axis=(0, 1))) / 2
    scale = float(
        max(
            np.ptp(faces[:, :, 0]),
            np.ptp(faces[:, :, 1]),
            np.ptp(faces[:, :, 2]),
            1.0,
        )
    )
    vertices = ((faces - center) / scale).tolist()
    colors = {"Elevation (m)": faces[:, :, 2].mean(axis=1).tolist()}
    alignment = None
    if optical is not None:
        data, alignment = display_align(optical, grid)
        f = grid["affine"]
        r = np.rint((faces[:, :, 1] - f[5]) / f[4] - 0.5).astype(int)
        c = np.rint((faces[:, :, 0] - f[2]) / f[0] - 0.5).astype(int)
        # A face with any unsupported optical vertex is not colored with
        # an inferred value. Elevation mesh remains independent of optics.
        a = data[r, c]
        bad = (
            np.pad((~np.isfinite(data)).astype(np.int64), ((1, 0), (1, 0)))
            .cumsum(0)
            .cumsum(1)
        )
        y0, y1 = r.min(axis=1), r.max(axis=1) + 1
        x0, x1 = c.min(axis=1), c.max(axis=1) + 1
        finite = (bad[y1, x1] - bad[y0, x1] - bad[y1, x0] + bad[y0, x0]) == 0
        if finite.any():
            colors[optical.quantity + " (" + optical.unit + ")"] = [
                float(v.mean()) if ok else None for v, ok in zip(a, finite)
            ]
    return {
        "vertices": vertices,
        "colors": colors,
        "origin_m": center.tolist(),
        "normalization_m": scale,
        "grid": grid,
        "display_stride_cells": stride,
        "face_count": len(faces),
        "mesh_digest": _digest(faces),
        "sources": [terrain.receipt()]
        + ([optical.receipt()] if optical else []),
        "alignment": alignment,
        "qualification": "Sampled native terrain faces, physical XYZ scale, no NoData bridging. Optical coloring is display-only; not RGB imagery or a continuous measured surface.",
    }


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; object-src 'none'; base-uri 'none'">
<title>GeoFathom | Scientific scene</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#263746;font:14px system-ui,sans-serif}
header{background:white;padding:16px 24px;border-bottom:1px solid #d5dfe5;display:flex;align-items:center;gap:18px;flex-wrap:wrap}
h1{font-size:19px;margin:0}main{max-width:1400px;margin:auto;padding:16px}canvas{display:block;background:white;width:100%;height:65vh;min-height:280px;touch-action:none;border:1px solid #cfd9df;border-radius:6px}
button,select,input{font:inherit}button,select{padding:6px 10px;border:1px solid #b9c8d1;border-radius:5px;background:white;color:#263746}label{display:inline-flex;align-items:center;gap:8px}
footer{padding:12px;color:#526673;line-height:1.6}#legend{font-variant-numeric:tabular-nums}#value{min-height:24px}
</style></head><body><header><h1>Scientific terrain scene</h1><label>Color field <select id="field"></select></label><label>Azimuth <input id="az" type="range" min="-180" max="180" value="-45"></label><label>Elevation <input id="el" type="range" min="10" max="90" value="40"></label><label>Zoom <input id="zoom" type="range" min="50" max="250" value="100"></label><button id="reset">Reset</button></header><main>
<canvas id="canvas" aria-label="Rotatable native terrain display mesh"></canvas><footer><div id="legend"></div><div id="value" aria-live="polite"></div><div id="note"></div></footer></main>
<script type="application/json" id="evidence">__PAYLOAD__</script>
<script>
"use strict";
const d=JSON.parse(document.getElementById("evidence").textContent),cv=document.getElementById("canvas"),ctx=cv.getContext("2d");
const field=document.getElementById("field"),az=document.getElementById("az"),el=document.getElementById("el"),zoom=document.getElementById("zoom"),legend=document.getElementById("legend"),value=document.getElementById("value");
for(const key of Object.keys(d.colors)){const o=document.createElement("option");o.value=key;o.textContent=key;field.append(o)}
document.getElementById("note").textContent=d.qualification+" Faces: "+d.face_count+"; native stride: "+d.display_stride_cells+" cells. Drag to rotate; select a face to inspect its recorded display value.";
let polygons=[];
function draw(){
 const width=cv.clientWidth,height=cv.clientHeight,D=Math.min(devicePixelRatio||1,2);
 cv.width=Math.round(width*D);cv.height=Math.round(height*D);ctx.setTransform(D,0,0,D,0,0);ctx.clearRect(0,0,width,height);
 const a=Number(az.value)*Math.PI/180,e=Number(el.value)*Math.PI/180,s=Math.min(width,height)*.90*Number(zoom.value)/100;
 const ca=Math.cos(a),sa=Math.sin(a),ce=Math.cos(e),se=Math.sin(e);
 const vals=d.colors[field.value];let lo=Infinity,hi=-Infinity;
 for(const v of vals){if(v!==null){lo=Math.min(lo,v);hi=Math.max(hi,v)}}
 const project=v=>{const x=ca*v[0]-sa*v[1],y=sa*v[0]+ca*v[1];return [width/2+x*s,height/2-(se*y+ce*v[2])*s,ce*y-se*v[2]]};
 polygons=d.vertices.map((face,i)=>{const p=face.map(project);return {p,i,z:p.reduce((n,v)=>n+v[2],0)/4}}).sort((a,b)=>b.z-a.z);
 for(const o of polygons){const v=vals[o.i];if(v===null)continue;const t=hi===lo ? 0.5 : (v-lo)/(hi-lo);ctx.fillStyle="hsl("+String(235-195*t)+",55%,"+String(32+27*t)+"%)";ctx.beginPath();ctx.moveTo(o.p[0][0],o.p[0][1]);for(let i=1;i<4;i++)ctx.lineTo(o.p[i][0],o.p[i][1]);ctx.closePath();ctx.fill()}
 legend.textContent=field.value+" | blue "+lo.toPrecision(6)+" → yellow "+hi.toPrecision(6)+" | projected coordinates: "+d.grid.crs;
}
for(const control of [az,el,zoom,field])control.addEventListener("input",draw);
document.getElementById("reset").addEventListener("click",()=>{az.value=-45;el.value=40;zoom.value=100;draw()});
let drag=null,moved=false;cv.addEventListener("pointerdown",e=>{drag=[e.clientX,e.clientY,Number(az.value),Number(el.value)];moved=false;cv.setPointerCapture(e.pointerId)});
cv.addEventListener("pointermove",e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];if(Math.abs(dx)+Math.abs(dy)>4)moved=true;if(moved){az.value=Math.max(-180,Math.min(180,drag[2]+dx*.5));el.value=Math.max(10,Math.min(90,drag[3]-dy*.3));draw()}});
cv.addEventListener("pointerup",e=>{drag=null;if(moved)return;const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;for(let j=polygons.length-1;j>=0;j--){const o=polygons[j],v=d.colors[field.value][o.i];if(v===null)continue;let inside=false;for(let i=0,k=3;i<4;k=i++){const a=o.p[i],b=o.p[k];if((a[1]>y)!=(b[1]>y)&&x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])inside=!inside}if(inside){value.textContent="Face "+o.i+" • "+field.value+": "+v.toPrecision(8)+" (mean of four sampled vertices)";return}}value.textContent="No supported display face selected."});
cv.addEventListener("pointercancel",()=>{drag=null});
new ResizeObserver(draw).observe(cv);draw();
</script></body></html>"""


def render_scene(terrain, optical=None):
    payload = scene_payload(terrain, optical)
    data = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    # JSON data never becomes executable markup, even for untrusted source titles.
    safe = (
        data.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    html = HTML.replace("__PAYLOAD__", safe).encode("utf-8")
    if len(html) > 12_000_000:
        raise SpatialSupportError("Interactive scene byte budget exceeded")
    return html, {
        "kind": "interactive_terrain_scene",
        "status": "rendered",
        "face_count": payload["face_count"],
        "mesh_digest": payload["mesh_digest"],
        "sources": payload["sources"],
        "alignment": payload["alignment"],
        "payload_sha256": sha256(data.encode("utf-8")).hexdigest(),
        "html_sha256": sha256(html).hexdigest(),
        "qualification": payload["qualification"],
    }
