import os, sys, zipfile, tempfile, traceback, threading, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_log = []; _done = [False]; _ok = [False]; _root = [None]
def _l(*a): _log.append(' '.join(str(x) for x in a))
def get_log(): return '\n'.join(_log)
def is_done(): return _done[0]
def is_ok(): return _ok[0]
def prepare(mod_path):
    """extract the mod and return its portable meshes as JSON [[material, role, tris], ...]"""
    import port14
    root = mod_path
    if mod_path.lower().endswith('.zip'):
        root = tempfile.mkdtemp(prefix='mod_'); zipfile.ZipFile(mod_path).extractall(root)
    _root[0] = root
    return json.dumps(port14.list_meshes(root))
def start(out_path, select_csv):
    """port the chosen meshes (comma separated materials) into the bundled base pack"""
    _log.clear(); _done[0] = False; _ok[0] = False
    def work():
        try:
            import port14
            base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Cody_Rhodes_25.pac')
            sel = set(x for x in select_csv.split(',') if x)
            port14.run_fit(base, _root[0], out_path, log=_l, select=sel); _l('DONE'); _ok[0] = True
        except SystemExit as e: _l('FAILED: %s' % e)
        except Exception: _l(traceback.format_exc())
        _done[0] = True
    threading.Thread(target=work, daemon=True).start()
