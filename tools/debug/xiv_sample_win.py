"""Reports an XIV_SAMPLE profile taken on Windows (sampler_win.c).

  python tools/debug/xiv_sample_win.py <samples> [--exe build/xivboot.exe]
      [--thread TID] [--top 40] [--wall] [--last SECONDS]

Weighs each sample by the cycles its thread used since the last one, so
the numbers are CPU time (--wall counts samples instead). Lists the threads by CPU time, then the functions by
self and by total time. Game names are the PDB's public
symbols (llvm-pdbutil, cached in <pdb>.syms); other code is named
module+offset from <samples>.mods.
"""
import argparse
import bisect
import collections
import os
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MAGIC = 0x31574d4153564958
DEPTH = 24
REC = struct.Struct('<4I%dQ' % DEPTH)


def read(path):
    """Yields (tid, ms, kcycles, [pc...]) and sets BASE."""
    global BASE  # pylint: disable=global-statement
    with open(path, 'rb') as f:
        magic, base = struct.unpack('<2Q', f.read(16))
        if magic != MAGIC:
            raise SystemExit(path + ': not a Windows XIV_SAMPLE file')
        BASE = base
        while True:
            b = f.read(REC.size)
            if len(b) < REC.size:
                return
            v = REC.unpack(b)
            tid, ms, kcycles, n = v[:4]
            yield tid, ms, kcycles, list(v[4:4 + n])


BASE = 0


def modules(path):
    """(base, end, file name) of each module the sampler listed."""
    mods = []
    try:
        with open(path + '.mods', encoding='utf-8', errors='replace') as f:
            for line in f:
                base, size, name = line.rstrip('\n').split(' ', 2)
                base = int(base, 16)
                mods.append((base, base + int(size, 16),
                             os.path.basename(name)))
    except OSError:
        pass
    return mods


def pdbutil():
    found = shutil.which('llvm-pdbutil')
    if found:
        return found
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import build_windows  # pylint: disable=import-outside-toplevel
    return os.path.join(build_windows.find_clang(), 'llvm-pdbutil.exe')


def private_functions(pdb):
    """(section, offset, name) of every function the modules list.

    The public symbols leave out static functions, so samples in one were
    named after the public function before it.
    """
    syms, name = [], None
    with subprocess.Popen([pdbutil(), 'dump', '-symbols', pdb],
                          stdout=subprocess.PIPE, text=True,
                          errors='replace') as p:
        for line in p.stdout:
            if 'S_LPROC32' in line or 'S_GPROC32' in line:
                name = line.split('`')[1] if '`' in line else None
            elif name and 'addr =' in line:
                at = line.split('addr =')[1].split(',')[0].strip()
                s_, off = at.split(':')
                syms.append((int(s_), int(off), name))
                name = None
    return syms


def public_symbols(exe):
    """Sorted (rva, name) of the PDB's public functions, cached by mtime."""
    pdb = os.path.splitext(exe)[0] + '.pdb'
    cache = pdb + '.syms'
    if (os.path.exists(cache) and
            os.path.getmtime(cache) >= os.path.getmtime(pdb)):
        with open(cache, encoding='utf-8') as f:
            return [(int(r, 16), n) for r, n in
                    (line.split(' ', 1) for line in f.read().splitlines())]
    out = subprocess.run([pdbutil(), 'dump', '-publics', '-section-headers',
                          pdb], capture_output=True, text=True,
                         check=True).stdout.splitlines()
    sections, syms, name = {}, [], None
    sec = 0
    for line in out:
        t = line.strip()
        if t.startswith('SECTION HEADER #'):
            sec = int(t.split('#')[1])
        elif t.endswith('virtual address') and sec:
            sections[sec] = int(t.split()[0], 16)
        elif 'S_PUB32' in t:
            name = t.split('`')[1]
        elif name and t.startswith('flags =') and 'addr =' in t:
            if 'function' in t:
                s_, off = t.split('addr =')[1].strip().split(':')
                syms.append((int(s_), int(off), name))
            name = None
    syms += private_functions(pdb)
    table = sorted({sections.get(s_, 0) + off: n
                    for s_, off, n in syms}.items())
    with open(cache, 'w', encoding='utf-8') as f:
        f.write('\n'.join('%x %s' % e for e in table))
    return table


def names(exe, pcs, mods):
    """Maps each pc to its function name, or module+offset."""
    exe_name = os.path.basename(exe).lower()
    table = None
    rvas = []
    result = {}
    for pc in pcs:
        mod = next((m for m in mods if m[0] <= pc < m[1]), None)
        if mod and mod[2].lower() != exe_name:
            result[pc] = '%s+0x%x' % (mod[2], pc - mod[0])
            continue
        if table is None:
            table = public_symbols(exe)
            rvas = [r for r, _ in table]
        # a return address points after the call: look up the call itself
        rva = pc - BASE - 1
        i = bisect.bisect_right(rvas, rva) - 1
        result[pc] = table[i][1] if i >= 0 else '0x%x' % pc
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('samples')
    ap.add_argument('--exe', default=os.path.join(ROOT, 'build',
                                                  'xivboot.exe'))
    ap.add_argument('--thread', type=int)
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--wall', action='store_true',
                    help='count every sample once (where threads wait) '
                    'instead of by the CPU time they used')
    ap.add_argument('--last', type=float,
                    help='only the last this many seconds')
    a = ap.parse_args()

    recs = list(read(a.samples))
    if recs and a.last:
        end = recs[-1][1]
        recs = [r for r in recs if r[1] >= end - a.last * 1000]
    if not recs:
        raise SystemExit('no samples')
    span = (recs[-1][1] - recs[0][1]) / 1000.0 or 1.0
    weight = (lambda r: 1) if a.wall else (lambda r: r[2])
    pcs = {p for r in recs for p in r[3]}
    name = names(a.exe, pcs, modules(a.samples))

    by_thread = collections.Counter()
    top_of = collections.defaultdict(collections.Counter)
    for r in recs:
        by_thread[r[0]] += weight(r)
        top_of[r[0]][name[r[3][0]]] += weight(r)
    unit = 'samples' if a.wall else 'CPU s at 3 GHz'
    scale = 1 if a.wall else 1 / 3e6
    print('%d samples over %.1f s' % (len(recs), span))
    print('\nthreads (%s, top function):' % unit)
    for tid, n in by_thread.most_common(14):
        print('  %6d %8.1f  %s' % (tid, n * scale,
                                   top_of[tid].most_common(1)[0][0]))

    if a.thread:
        recs = [r for r in recs if r[0] == a.thread]
    total = sum(weight(r) for r in recs) or 1
    self_c, incl = collections.Counter(), collections.Counter()
    for r in recs:
        self_c[name[r[3][0]]] += weight(r)
        for fn in {name[p] for p in r[3]}:
            incl[fn] += weight(r)
    title = ' (thread %d)' % a.thread if a.thread else ''
    print('\nself%s:' % title)
    for fn, n in self_c.most_common(a.top):
        print('  %5.1f%%  %s' % (100.0 * n / total, fn))
    print('\ntotal%s:' % title)
    for fn, n in incl.most_common(a.top):
        print('  %5.1f%%  %s' % (100.0 * n / total, fn))


if __name__ == '__main__':
    main()
