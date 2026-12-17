"""GPU 3D viewer for a ported 2K14 .pac: writes one self-contained HTML page (WebGL 2 = OpenGL ES 3.0 on the GPU) and opens it.
   Works in any desktop browser and in an Android WebView.   python viewer_gl.py MODEL.pac [OUT.html]"""
import os, sys, io, json, base64, webbrowser
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TEMPLATE = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>2K14 pack viewer</title><style>
html,body{margin:0;height:100%;background:#1b1d22;color:#ddd;font:13px system-ui,sans-serif;overflow:hidden;touch-action:none}
canvas{width:100%;height:100%;display:block}
#ui{position:fixed;left:8px;top:8px;max-height:92%;overflow:auto;background:#000a;padding:8px 10px;border-radius:8px}
#ui label{display:block;white-space:nowrap;padding:2px 0}#ui button{margin:2px 2px 6px 0}
#info{position:fixed;right:10px;bottom:8px;opacity:.7}
</style></head><body><canvas id="c"></canvas>
<div id="ui"><b>__TITLE__</b><br>
<button onclick="full()">Full</button><button onclick="face()">Face</button><button onclick="setView(0)">Front</button><button onclick="setView(90)">Side</button><button onclick="setView(180)">Back</button><button onclick="spin=!spin">Spin</button>
<label><input type="checkbox" id="alphaOn" checked> alpha-tested hair</label>
__LINKS__<details><summary>meshes</summary><div id="list"></div></details></div><div id="info">drag = rotate · wheel / pinch = zoom · two fingers / right-drag = pan</div>
<script>
const DATA=__DATA__;
function b64(s,T){const b=atob(s),n=b.length,u=new Uint8Array(n);for(let i=0;i<n;i++)u[i]=b.charCodeAt(i);return new T(u.buffer)}
const P=b64(DATA.pos,Float32Array),N=b64(DATA.nrm,Float32Array),UV=b64(DATA.uv,Float32Array),IX=b64(DATA.idx,Uint32Array);
const cv=document.getElementById('c'),gl=cv.getContext('webgl2',{antialias:true});
if(!gl){document.body.innerHTML='<p style="padding:20px">This browser has no WebGL 2.</p>'}
const VS=`#version 300 es
in vec3 p;in vec3 n;in vec2 uv;uniform mat4 mv,pr;out vec3 vn;out vec2 vuv;out vec3 vp;
void main(){vec4 q=mv*vec4(p,1.);vp=q.xyz;vn=mat3(mv)*n;vuv=uv;gl_Position=pr*q;}`;
const FS=`#version 300 es
precision highp float;in vec3 vn;in vec2 vuv;in vec3 vp;uniform sampler2D tex;uniform int alphaOn;uniform vec3 flat3;uniform int useTex;out vec4 o;
void main(){vec4 t=texture(tex,vuv,-1.2);if(alphaOn==1&&t.a<.5)discard;vec3 c=useTex==1?t.rgb:flat3;
vec3 nn=normalize(vn);if(!gl_FrontFacing)nn=-nn;vec3 L=normalize(vec3(.35,.6,.8));float d=max(dot(nn,L),0.);o=vec4(c*(.5+.62*d),1.);}`;
function sh(t,s){const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(x);return x}
const pg=gl.createProgram();gl.attachShader(pg,sh(gl.VERTEX_SHADER,VS));gl.attachShader(pg,sh(gl.FRAGMENT_SHADER,FS));gl.linkProgram(pg);gl.useProgram(pg);
const vao=gl.createVertexArray();gl.bindVertexArray(vao);
function buf(a,loc,n){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,a,gl.STATIC_DRAW);const l=gl.getAttribLocation(pg,loc);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,0,0)}
buf(P,'p',3);buf(N,'n',3);buf(UV,'uv',2);
const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,IX,gl.STATIC_DRAW);
const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([150,120,105,255]));
let ready=false;const im=new Image();im.onload=()=>{gl.bindTexture(gl.TEXTURE_2D,tex);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);
gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,im);gl.generateMipmap(gl.TEXTURE_2D);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
const e=gl.getExtension('EXT_texture_filter_anisotropic');if(e)gl.texParameterf(gl.TEXTURE_2D,e.TEXTURE_MAX_ANISOTROPY_EXT,8);ready=true};im.src='data:image/png;base64,'+DATA.atlas;
const U=n=>gl.getUniformLocation(pg,n);
// mesh list
const meshes=DATA.meshes,vis=meshes.map(()=>true),list=document.getElementById('list');
meshes.forEach((m,i)=>{const l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.checked=true;c.onchange=()=>vis[i]=c.checked;l.appendChild(c);l.append(' '+m.name+' ('+m.tris+' tris)');list.appendChild(l)});
// camera
const mn=[1e9,1e9,1e9],mx=[-1e9,-1e9,-1e9];for(let i=0;i<P.length;i+=3)for(let k=0;k<3;k++){mn[k]=Math.min(mn[k],P[i+k]);mx[k]=Math.max(mx[k],P[i+k])}
let tgt=[0,0,0].map((_,k)=>(mn[k]+mx[k])/2),size=Math.max(mx[0]-mn[0],mx[1]-mn[1],mx[2]-mn[2]),yaw=Math.PI,pitch=0,dist=size*1.7,spin=false;const mid=tgt.slice();
function setView(a){yaw=(a+180)*Math.PI/180;pitch=0}
function face(){setView(0);tgt=[mid[0],mx[1]-size*.075,mid[2]];dist=size*.3}
function full(){tgt=mid.slice();dist=size*1.7;setView(0)}
function mul(a,b){const o=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s}return o}
function persp(f,a,n,fa){const t=1/Math.tan(f/2);return new Float32Array([t/a,0,0,0,0,t,0,0,0,0,(fa+n)/(n-fa),-1,0,0,2*fa*n/(n-fa),0])}
function trans(x,y,z){return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1])}
function rotX(a){const c=Math.cos(a),s=Math.sin(a);return new Float32Array([1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1])}
function rotY(a){const c=Math.cos(a),s=Math.sin(a);return new Float32Array([c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1])}
let drag=null,pts={};
cv.addEventListener('pointerdown',e=>{cv.setPointerCapture(e.pointerId);pts[e.pointerId]=[e.clientX,e.clientY];drag={b:e.button,x:e.clientX,y:e.clientY,d:0}});
cv.addEventListener('pointerup',e=>{delete pts[e.pointerId];drag=null});cv.addEventListener('pointercancel',e=>{delete pts[e.pointerId];drag=null});
cv.addEventListener('pointermove',e=>{const ids=Object.keys(pts);if(!pts[e.pointerId])return;
 if(ids.length==2){const o=ids.find(k=>k!=e.pointerId),q=pts[o],a=pts[e.pointerId];const d0=Math.hypot(a[0]-q[0],a[1]-q[1]);pts[e.pointerId]=[e.clientX,e.clientY];const d1=Math.hypot(e.clientX-q[0],e.clientY-q[1]);if(d0>0)dist=Math.min(Math.max(dist*d0/d1,size*.05),size*6);
  const dx=(e.clientX-a[0])*dist/cv.clientHeight,dy=(e.clientY-a[1])*dist/cv.clientHeight;pan(dx,dy);return}
 const dx=e.clientX-pts[e.pointerId][0],dy=e.clientY-pts[e.pointerId][1];pts[e.pointerId]=[e.clientX,e.clientY];
 if(drag&&(drag.b==2||e.shiftKey))pan(dx*dist/cv.clientHeight,dy*dist/cv.clientHeight);else{yaw+=dx*.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.008))}});
function pan(dx,dy){tgt[0]-=dx*Math.cos(yaw);tgt[2]-=dx*Math.sin(yaw);tgt[1]+=dy}
cv.addEventListener('wheel',e=>{e.preventDefault();dist=Math.min(Math.max(dist*Math.exp(e.deltaY*.001),size*.05),size*6)},{passive:false});
cv.addEventListener('contextmenu',e=>e.preventDefault());cv.addEventListener('dblclick',full);
function frame(){const dpr=window.devicePixelRatio||1,w=cv.clientWidth*dpr|0,h=cv.clientHeight*dpr|0;if(cv.width!=w||cv.height!=h){cv.width=w;cv.height=h}
 gl.viewport(0,0,w,h);gl.clearColor(.047,.075,.12,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);
 if(spin)yaw+=.01;
 const mv=mul(trans(0,0,-dist),mul(rotX(pitch),mul(rotY(yaw),trans(-tgt[0],-tgt[1],-tgt[2]))));
 gl.uniformMatrix4fv(U('mv'),false,mv);gl.uniformMatrix4fv(U('pr'),false,persp(.7,w/h,size*.02,size*20));
 gl.uniform1i(U('alphaOn'),document.getElementById('alphaOn').checked?1:0);gl.uniform1i(U('useTex'),ready&&texOn?1:0);gl.uniform3f(U('flat3'),.6,.47,.41);
 gl.bindVertexArray(vao);
 meshes.forEach((m,i)=>{if(vis[i])gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,m.o*4)});
 requestAnimationFrame(frame)}
let texOn=true;
if(parent!==window){document.getElementById('ui').style.display='none';document.getElementById('info').style.display='none';
 parent.postMessage({ek:'meshes',meshes:meshes.map(m=>({name:m.name,tris:m.tris}))},'*')}
addEventListener('message',ev=>{const d=ev.data||{};if(!d.ek)return;
 if(d.ek=='view'){if(d.a=='full')full();else if(d.a=='face')face();else setView(d.a)}
 else if(d.ek=='tex')texOn=!!d.on;else if(d.ek=='alpha')document.getElementById('alphaOn').checked=!!d.on;
 else if(d.ek=='vis')vis[d.i]=!!d.on;else if(d.ek=='spin')spin=!!d.on});
frame();window.__ready=()=>ready;
</script></body></html>'''


def scene_arrays(pac, section=0):
    """(positions, normals, uvs, indices, meshes, atlas RGBA image) of a 2K14 pack: main model + hair model"""
    import viewer14 as V, viewer_core as VC, jboy19
    from pac14 import read_pac
    from viewer14 import decode_dds
    secs = pac if isinstance(pac, list) else read_pac(open(pac, 'rb').read() if isinstance(pac, str) else pac)      # a pre-parsed list of sections avoids decoding the pack again
    sec = secs[section]; texd = V.textures_of(sec)
    atlas = decode_dds(texd['color']).convert('RGBA') if 'color' in texd else Image.new('RGBA', (64, 64), (150, 120, 105, 255))
    P, N, U, I, meshes = [], [], [], [], []; base = 0; off = 0
    for mem in sec['mem']:
        if mem['id'] not in (None, 0x2710): continue
        x = mem['data']; m = jboy19.read_jboy(x)
        for i, p in enumerate(m['meshes']):
            pos, nrm, uv = V.jboy_mesh(x, m, i); tris = np.asarray(VC.strip_tris(x, p)).reshape(-1, 3)
            if not len(tris): continue
            P.append(np.asarray(pos, np.float32)); N.append(np.asarray(nrm, np.float32)); U.append(np.asarray(uv, np.float32)); I.append((tris + base).astype(np.uint32).reshape(-1))
            name = 'hair / beard' if mem['id'] == 0x2710 else 'mesh %d (%s)' % (i, p['group'])
            meshes.append({'name': name, 'tris': int(len(tris)), 'o': off, 'n': int(len(tris) * 3)}); base += len(pos); off += len(tris) * 3
    P = np.concatenate(P); N = np.concatenate(N); U = np.concatenate(U); I = np.concatenate(I)
    P = P * np.array([-1, -1, 1], np.float32); N = N * np.array([-1, -1, 1], np.float32)        # 2K14 y is negative-up; x is flipped too so the character is not mirrored (its right arm is on the left of a front view)
    return P, N, U, I, meshes, atlas


def build_html(pac, out_html, title=None, atlas_max=2048, section=0, links=''):
    P, N, U, I, meshes, atlas = scene_arrays(pac, section)
    name = os.path.basename(pac) if isinstance(pac, str) else 'pack'
    if max(atlas.size) > atlas_max: atlas = atlas.resize((atlas_max, atlas_max * atlas.size[1] // atlas.size[0]), Image.LANCZOS)
    b = io.BytesIO(); atlas.save(b, 'PNG', optimize=False)
    e = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    lo, hi = P.min(0), P.max(0); head_y = hi[1] - 0.09 * (hi[1] - lo[1]); c = (lo + hi) / 2
    data = {'pos': e(P), 'nrm': e(N), 'uv': e(U), 'idx': e(I), 'atlas': base64.b64encode(b.getvalue()).decode(), 'meshes': meshes}
    html = TEMPLATE.replace('__DATA__', json.dumps(data)).replace('__TITLE__', title or name).replace('__LINKS__', links)
    open(out_html, 'w', encoding='utf-8').write(html); return out_html


def count_sections(pac):
    from pac14 import read_pac
    return len(read_pac(open(pac, 'rb').read() if isinstance(pac, str) else pac))


def build_all(pac, out_html=None):
    """one page per attire in the pack (ring attire = section 1, entrance attire = section 2); each page links to the other. Returns the list of pages."""
    from pac14 import read_pac
    out_html = out_html or os.path.splitext(pac)[0] + '_view.html'; stem0 = os.path.splitext(out_html)[0]
    _c = [out_html] + [f for f in sorted(__import__('glob').glob(stem0 + '_entrance*.html'))]
    if all(os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(pac) for f in _c) and os.path.getmtime(out_html) > os.path.getmtime(__file__): return _c      # up-to-date pages from an earlier open: instant
    secs = read_pac(open(pac, 'rb').read()); n = len(secs); stem = os.path.splitext(out_html)[0]
    names = [out_html] + ['%s_entrance%s.html' % (stem, '' if k == 1 else k) for k in range(1, n)]
    labels = ['Ring attire'] + ['Entrance attire' if n == 2 else 'Attire %d' % (k + 1) for k in range(1, n)]
    for k in range(n):
        links = ''.join('<a href="%s" style="color:#8cf;margin-right:8px">%s</a>' % (os.path.basename(names[j]), labels[j]) for j in range(n) if j != k)
        build_html(secs, names[k], title='%s - %s' % (os.path.basename(pac), labels[k]), section=k, links=('<div>' + links + '</div>') if n > 1 else '')
    return names


def open_viewer(pac, out_html=None):
    pages = build_all(pac, out_html); webbrowser.open('file://' + os.path.abspath(pages[0])); return pages[0]


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    print('wrote', open_viewer(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
