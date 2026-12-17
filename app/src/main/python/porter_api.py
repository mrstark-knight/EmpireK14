"""Ring attire / entrance attire porting.  A 2K14 .pac can hold two attires (ring = first, entrance = second), so one pack carries both; each mesh goes to the ring attire, the entrance attire, or both."""
import os, sys, zipfile, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def prepare_mod(path):
    """a mod folder, a .zip (also a split .zip/.z01...) that is extracted to a temp folder, or a 2K19 .pac (unpacked into a 2K26-like folder)"""
    import src19
    d19 = src19.prepare(path)
    if d19: return d19
    if path.lower().endswith('.zip'):
        d = tempfile.mkdtemp(prefix='mod2k26_'); zipfile.ZipFile(path).extractall(d); return d
    return path


def list_attires(mod_path):
    import engine
    return engine.list_attires(mod_path)


def list_meshes(mod_path, attire=None):
    import port14
    return port14.list_meshes(mod_path, attire)


def port_targets(mod_path, targets, log=print, options=None):
    """targets: [{'name': 'ring'|'entrance', 'base': base.pac, 'out': out.pac, 'select': iterable of material names or None for all}]
    options: extra port14.run_fit keywords, e.g. {'keep_skeleton': True, 'convert_eyes': True, 'hair': False}.
    Targets with an empty selection are skipped.  Returns the list of written files."""
    import port14
    written = []
    for t in targets:
        sel = None if t.get('select') is None else set(t['select'])
        if sel is not None and not sel:
            log('--- %s: nothing selected, skipped' % t['name']); continue
        log('--- %s attire -> %s' % (t['name'], t['out']))
        port14.run_fit(t['base'], mod_path, t['out'], log=log, select=sel, **(options or {})); written.append(t['out'])
    return written


def port_pack(mod_path, base, out, ring, entrance, log=print, options=None):
    """ONE .pac with the ring attire (section 1) and the entrance attire (section 2).  ring / entrance: mesh keys (None = all, empty = skip that attire)."""
    import port14
    log('--- %s' % out)
    port14.run_pack(base, mod_path, out, ring, entrance, log=log, **(options or {})); return [out]
