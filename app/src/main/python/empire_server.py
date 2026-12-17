"""EmpireK14 backend (shared by the PC app and the Android app): a tiny local web server that serves the UI (ui/index.html) and a JSON API.
PC: empirek14.py starts it and opens a window.   Android: MainActivity starts it through Chaquopy and shows the UI in a WebView."""
import os, sys, io, re, json, time, shutil, zipfile, tempfile, threading, traceback, subprocess, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

ST = dict(platform='pc', work=None, base=None, mod_root=None, mod_name='', attires=[], attire='', meshes=[], out=None, views=[], log=[], busy=False, done=True, ok=True, result=None, progress=0.0, job='')
LOCK = threading.Lock()


def log(*a):
    with LOCK: ST['log'].append(' '.join(str(x) for x in a))
    ST['progress'] = min(0.95, ST['progress'] + (0.95 - ST['progress']) * 0.045)


def _job(name, fn):
    """run fn() in a background thread; the UI polls /api/status"""
    with LOCK:
        if ST['busy']: return dict(error='busy')
        ST.update(busy=True, done=False, ok=False, result=None, progress=0.02, job=name); ST['log'] = []
    def run():
        try: ST['result'] = fn(); ST['ok'] = True
        except SystemExit as e: log('FAILED: %s' % e)
        except Exception: log(traceback.format_exc()); log('FAILED')
        ST['progress'] = 1.0; ST['done'] = True; ST['busy'] = False
    threading.Thread(target=run, daemon=True).start(); return dict(started=name)


# ---------------------------------------------------------------- mod archives
def _tool(*names):
    for n in names:
        p = shutil.which(n)
        if p: return p


def extract_mod(paths):
    """paths: a folder, a .zip, a .7z/.rar, or the parts of a split archive (.zip.001 ... / .z01 ...). Returns the extracted folder."""
    paths = [p for p in paths if p]
    if len(paths) == 1 and os.path.isdir(paths[0]): return paths[0]
    try:                                                                                                          # a WWE 2K19 .pac (or a zip / split zip holding one)
        import src19
        for p in sorted(paths, key=lambda p: (not p.lower().endswith(('.pac', '.zip')), p)):
            if os.path.isfile(p) and (p.lower().endswith(('.pac', '.zip')) or src19._kind(p)):
                d19 = src19.prepare(p)
                if d19: return d19
    except SystemExit: raise
    except Exception as e: log('2K19 check skipped: %s' % e)
    first = sorted(paths, key=lambda p: (not re.search(r'\.(zip|7z|rar)$|\.0*1$', p, re.I), p))[0]
    parts = sorted(paths)
    d = tempfile.mkdtemp(prefix='mod_', dir=ST['work'])
    if re.search(r'\.\d{3}$', parts[0]) or (len(parts) > 1 and re.search(r'\.\d{3}$', parts[-1])):                  # plain split (7-Zip style): the parts are one file
        joined = os.path.join(ST['work'], 'joined_%d.zip' % int(time.time()))
        with open(joined, 'wb') as o:
            for p in sorted(x for x in parts if re.search(r'\.\d{3}$', x)):
                with open(p, 'rb') as i: shutil.copyfileobj(i, o, 1 << 20)
        first = joined
    low = first.lower()
    if low.endswith('.zip') and not any(re.search(r'\.z\d\d$', p, re.I) for p in parts) or re.search(r'\.\d{3}$', low) or first.endswith('.zip'):
        try: zipfile.ZipFile(first).extractall(d); return d
        except zipfile.BadZipFile:
            pass
    z7 = _tool('7z', '7za', '7zr', '7zz')
    if z7:
        log('extracting with 7-Zip ...'); r = subprocess.run([z7, 'x', '-y', '-o' + d, first], capture_output=True, text=True)
        if r.returncode == 0: return d
        log(r.stdout[-500:], r.stderr[-500:])
    if low.endswith('.7z'):
        try:
            import py7zr; py7zr.SevenZipFile(first).extractall(d); return d
        except ImportError: pass
    if low.endswith('.rar'):
        bt = _tool('unrar', 'bsdtar', 'unar')
        if bt:
            cmd = [bt, 'x', '-y', first, d] if 'unrar' in bt else ([bt, '-xf', first, '-C', d] if 'bsdtar' in bt else [bt, '-o', d, first])
            if subprocess.run(cmd, capture_output=True).returncode == 0: return d
        try:
            import rarfile; rarfile.RarFile(first).extractall(d); return d
        except Exception: pass
    if any(re.search(r'\.z\d\d$', p, re.I) for p in parts):
        zp = _tool('zip')
        if zp:
            out = os.path.join(ST['work'], 'joined_z.zip')
            if subprocess.run([zp, '-s', '0', first if first.lower().endswith('.zip') else [p for p in parts if p.lower().endswith('.zip')][0], '--out', out], capture_output=True).returncode == 0:
                zipfile.ZipFile(out).extractall(d); return d
    raise SystemExit('cannot open this archive (%s). Use a .zip, or extract it and choose the folder (.7z / .rar need 7-Zip installed).' % os.path.basename(first))


# ---------------------------------------------------------------- API
def api_info(_):
    base = ST['base']
    return dict(platform=ST['platform'], base=base, base_name=os.path.basename(base or ''), mod=ST['mod_name'], attires=ST['attires'], attire=ST['attire'], meshes=ST['meshes'], out=ST['out'], out_default=ST.get('out_default', ''), views=ST['views'],
                busy=ST['busy'], ver='EmpireK14 1.0')


def _load_meshes(attire):
    import porter_api as A
    ST['attire'] = attire or ''; ST['meshes'] = [list(m) for m in A.list_meshes(ST['mod_root'], attire or None)]
    log('%d pieces found' % len(ST['meshes']))


def api_set_mod(d):
    paths = d.get('paths') or ([d['path']] if d.get('path') else [])
    if not paths: return dict(error='no file')
    def work():
        import porter_api as A
        log('reading the mod ...'); root = extract_mod(paths); ST['mod_root'] = root
        ST['out_default'] = ''
        ST['mod_name'] = re.sub(r'(\.zip|\.7z|\.rar|\.\d{3}|\.z\d\d)+$', '', os.path.basename(paths[0].rstrip('/\\')), flags=re.I)
        if ST['platform'] == 'pc' and not paths[0].startswith(ST['work']): ST['out_default'] = os.path.join(os.path.dirname(os.path.abspath(paths[0].rstrip('/\\'))), ST['mod_name'] + '_2K14.pac')
        at = A.list_attires(root); ST['attires'] = at if len(at) > 1 else []
        _load_meshes(at[0] if len(at) > 1 else None); log('ready')
        return dict(mod=ST['mod_name'])
    return _job('mod', work)


def api_set_attire(d):
    if not ST['mod_root']: return dict(error='no mod')
    return _job('attire', lambda: (_load_meshes(d.get('attire')), dict())[1])


def api_set_base(d):
    p = d.get('path')
    if not p or not os.path.isfile(p): return dict(error='file not found')
    ST['base'] = p; return dict(base=p, base_name=os.path.basename(p))


def api_port(d):
    if not ST['mod_root']: return dict(error='Choose a 2K26 mod first.')
    ring = list(d.get('ring') or []); ent = list(d.get('entrance') or [])
    if not ring and not ent: return dict(error='Tick at least one piece.')
    o = d.get('options') or {}
    out = d.get('out') or os.path.join(ST['work'], 'out', (ST['mod_name'] or 'mod') + '_2K14.pac')
    os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
    kw = dict(keep_skeleton=bool(o.get('keep')), convert_eyes=bool(o.get('eyes', True)), hair=bool(o.get('hair', True)), max_quality=bool(o.get('maxq', True)), fit_skeleton=bool(o.get('fit')),
              hair_fill=int(o.get('hair_fill') or 11), max_hair_verts=int(o.get('hair_verts') or 64000), attire=ST['attire'] or None)
    def work():
        import port14, viewer_gl
        base = ST['base']; log('porting to %s' % out)
        if ent: port14.run_pack(base, ST['mod_root'], out, set(ring), set(ent), log=log, **kw)
        else: port14.run_fit(base, ST['mod_root'], out, log=log, select=set(ring), **kw)
        ST['out'] = out; log('DONE - building the 3D view ...')
        try: ST['views'] = _build_views(out)
        except Exception: log(traceback.format_exc())
        log('finished: ' + out); return dict(out=out, views=ST['views'])
    return _job('port', work)


def _build_views(pac):
    import viewer_gl
    vd = os.path.join(ST['work'], 'view'); os.makedirs(vd, exist_ok=True)
    stem = 'v%d' % int(time.time())
    pages = viewer_gl.build_all(pac, os.path.join(vd, stem + '.html'))
    return [dict(url='/view/' + os.path.basename(p), label=('Ring attire' if i == 0 else ('Entrance attire' if len(pages) == 2 else 'Attire %d' % (i + 1)))) for i, p in enumerate(pages)]


def api_preview(d):
    p = d.get('path') or ST['out']
    if not p or not os.path.isfile(p): return dict(error='no .pac to show')
    def work():
        log('building the 3D view ...'); ST['views'] = _build_views(p); log('ready'); return dict(views=ST['views'])
    return _job('view', work)


def api_status(d):
    since = int(d.get('since') or 0)
    return dict(log=ST['log'][since:], n=len(ST['log']), busy=ST['busy'], done=ST['done'], ok=ST['ok'], progress=ST['progress'], job=ST['job'], result=ST['result'])


def api_pick(d):
    """native file dialog (PC only), run in its own process so the server and Tk never share a thread"""
    r = subprocess.run([sys.executable, os.path.join(HERE, 'pick_file.py'), d.get('kind', 'pac'), d.get('start', '')], capture_output=True, text=True)
    if r.returncode == 3: return dict(error='no_dialog')
    ps = [x for x in r.stdout.split('\n') if x.strip()]
    return dict(paths=ps)


API = dict(info=api_info, set_mod=api_set_mod, set_attire=api_set_attire, set_base=api_set_base, port=api_port, preview=api_preview, status=api_status, pick=api_pick)


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a): pass

    def _send(self, code, body, ctype='application/json', extra=None):
        if isinstance(body, str): body = body.encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store')
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); p = urllib.parse.unquote(u.path)
        if p in ('/', '/index.html'): return self._send(200, open(os.path.join(HERE, 'ui', 'index.html'), 'rb').read(), 'text/html; charset=utf-8')
        if p.startswith('/view/'):
            f = os.path.join(ST['work'], 'view', os.path.basename(p))
            if os.path.isfile(f): return self._send(200, open(f, 'rb').read(), 'text/html; charset=utf-8')
        if p == '/download' and ST['out'] and os.path.isfile(ST['out']):
            return self._send(200, open(ST['out'], 'rb').read(), 'application/octet-stream', {'Content-Disposition': 'attachment; filename="%s"' % os.path.basename(ST['out'])})
        self._send(404, '{"error":"not found"}')

    def do_POST(self):
        u = urllib.parse.urlparse(self.path); p = u.path; n = int(self.headers.get('Content-Length') or 0)
        try:
            if p == '/api/upload':                                                                                  # raw file body -> work/uploads/<name>
                name = os.path.basename(urllib.parse.parse_qs(u.query).get('name', ['upload.bin'])[0]) or 'upload.bin'
                d = os.path.join(ST['work'], 'uploads'); os.makedirs(d, exist_ok=True); dst = os.path.join(d, name)
                with open(dst, 'wb') as o:
                    left = n
                    while left > 0:
                        b = self.rfile.read(min(1 << 20, left))
                        if not b: break
                        o.write(b); left -= len(b)
                return self._send(200, json.dumps(dict(path=dst)))
            body = json.loads(self.rfile.read(n) or b'{}') if n else {}
            m = p[len('/api/'):] if p.startswith('/api/') else ''
            if m not in API: return self._send(404, '{"error":"unknown call"}')
            return self._send(200, json.dumps(API[m](body)))
        except Exception:
            self._send(500, json.dumps(dict(error=traceback.format_exc()[-800:])))


def start(work_dir, platform='pc', base=None, port=0):
    """start the server in a thread; returns the port"""
    os.makedirs(work_dir, exist_ok=True); ST['work'] = work_dir; ST['platform'] = platform
    ST['base'] = base or next((os.path.join(HERE, f) for f in os.listdir(HERE) if f.lower().startswith('cody_rhodes') and f.endswith('.pac')), '')
    srv = ThreadingHTTPServer(('127.0.0.1', port), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]
