"""Ring attire / entrance attire porting.  Each 2K14 attire is its own .pac, so a mod's meshes can be sent to the ring pack, the entrance pack, or both."""
import os, sys, zipfile, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def prepare_mod(path):
    """a mod folder, or a .zip that is extracted to a temp folder"""
    if path.lower().endswith('.zip'):
        d = tempfile.mkdtemp(prefix='mod2k26_'); zipfile.ZipFile(path).extractall(d); return d
    return path


def list_meshes(mod_path):
    import port14
    return port14.list_meshes(mod_path)


def port_targets(mod_path, targets, log=print):
    """targets: [{'name': 'ring'|'entrance', 'base': base.pac, 'out': out.pac, 'select': iterable of material names or None for all}]
    Targets with an empty selection are skipped.  Returns the list of written files."""
    import port14
    written = []
    for t in targets:
        sel = None if t.get('select') is None else set(t['select'])
        if sel is not None and not sel:
            log('--- %s: nothing selected, skipped' % t['name']); continue
        log('--- %s attire -> %s' % (t['name'], t['out']))
        port14.run_fit(t['base'], mod_path, t['out'], log=log, select=sel); written.append(t['out'])
    return written
