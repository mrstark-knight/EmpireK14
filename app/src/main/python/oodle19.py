"""Oodle (Kraken) chunk reading - the "OODL" member codec of WWE 2K19 packs.

Header (24 bytes): 'OODL' ... u32 raw size @16, u32 packed size @20, then the stream. Streams whose Kraken blocks are all *stored* are read here;
real Kraken compression needs the game's own decoder, oo2core_N_win64.dll (WWE 2K19 folder): it is looked for next to the program, in the program's folders,
the current folder, the pack's folder and the usual Steam folder, or at the path in the environment variable EMPIREK19_OODLE.
"""
import ctypes
import os
import struct
import sys

HEADER = 24
KRAKEN_BLOCK = 0x40000
STORED_BIT = 0x40
NAMES = ['oo2core_%d_win64.dll' % n for n in range(9, 3, -1)]
_dll = None
_extra_dirs = []


class NeedsOodle(ValueError):
    pass


def add_search_dir(path):
    if path and path not in _extra_dirs:
        _extra_dirs.append(path)


def _roots():
    import paths
    r = []
    if os.environ.get('EMPIREK19_OODLE'):
        r.append(os.environ['EMPIREK19_OODLE'])
    r += list(_extra_dirs)
    r += [paths.ROOT, paths.CORE, os.path.dirname(os.path.abspath(sys.argv[0])) if sys.argv and sys.argv[0] else '', os.getcwd()]
    if getattr(sys, 'frozen', False):
        r.append(os.path.dirname(sys.executable))
    for var in ('PROGRAMFILES(X86)', 'PROGRAMFILES'):
        b = os.environ.get(var)
        if b:
            r.append(os.path.join(b, 'Steam', 'steamapps', 'common', 'WWE 2K19'))
    return [x for x in r if x]


def find_dll():
    global _dll
    if _dll is not None:
        return _dll
    for root in _roots():
        cands = [root] if (os.path.isfile(root) and root.lower().endswith('.dll')) else [os.path.join(root, n) for n in NAMES]
        for p in cands:
            if os.path.isfile(p):
                try:
                    d = ctypes.WinDLL(p) if hasattr(ctypes, 'WinDLL') else ctypes.CDLL(p)
                    d.OodleLZ_Decompress.restype = ctypes.c_longlong
                    _dll = d
                    return d
                except (OSError, AttributeError):
                    continue
    return None


def _stored(stream, expected):
    """Kraken stream whose every block is stored (2 header bytes, then the bytes as they are); None if any block is really compressed"""
    out = bytearray()
    at = 0
    while at + 2 <= len(stream) and len(out) < expected:
        if not stream[at] & STORED_BIT:
            return None
        want = min(KRAKEN_BLOCK, expected - len(out))
        head = ((stream[at] & 0x3F) << 8) | stream[at + 1]
        run = head if head and head <= want else want
        at += 2
        if at + run > len(stream):
            return None
        out += stream[at:at + run]
        at += run
    return bytes(out) if len(out) == expected else None


def unwrap(chunk):
    """an OODL / NONE / RAW chunk -> the bytes it holds. Raises NeedsOodle when the DLL is needed and not found"""
    tag = bytes(chunk[:4])
    raw, packed = struct.unpack_from('<II', chunk, 16)
    body = bytes(chunk[HEADER:HEADER + packed])
    if tag in (b'NONE', b'RAW '):
        return body[:raw] if raw else body
    st = _stored(body, raw)
    if st is not None:
        return st
    dll = find_dll()
    if dll is None:
        raise NeedsOodle('this pack has members compressed with Oodle (Kraken). Copy oo2core_6_win64.dll from your WWE 2K19 game folder next to EmpireK19 '
                         '(or set the environment variable EMPIREK19_OODLE to its path) and try again')
    out = ctypes.create_string_buffer(raw)
    got = dll.OodleLZ_Decompress(body, ctypes.c_longlong(len(body)), out, ctypes.c_longlong(raw), 0, 0, 0, None, 0, None, None, None, 0, 3)
    if got != raw:
        raise NeedsOodle(f'the Oodle decoder returned {got} bytes where {raw} were expected (wrong oo2core version?)')
    return out.raw[:raw]
