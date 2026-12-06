"""Build driver for the Windows (x64) client, with llvm-mingw's clang.

  python tools/build_windows.py translate --exe <ffxivgame.exe>
  python tools/build_windows.py xivboot --exe <ffxivgame.exe> [--debug]
      [--out build/<name>.exe]

The steps and the translation are build_posix.py's. This file swaps in the
Windows platform layer, the graphics back end and the libraries.

Needs llvm-mingw (UCRT) on PATH or in LLVM_MINGW, and the SDL3 MinGW
development release in build/dl/SDL3-<version> (fetched on first use).
XIV_GFX picks the renderer: d3d11 (default), d3d12, vulkan, gl or null.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

GFX = os.environ.get('XIV_GFX') or 'd3d11'
# build_posix.py checks XIV_GFX against its own back ends on import.
os.environ['XIV_GFX'] = 'null'
import build_posix as bp  # noqa: E402
os.environ['XIV_GFX'] = GFX

SDL_VERSION = '3.4.16'
SDL_DIR = os.path.join(ROOT, 'build', 'dl', 'SDL3-' + SDL_VERSION,
                       'x86_64-w64-mingw32')
SDL_URL = ('https://github.com/libsdl-org/SDL/releases/download/release-'
           f'{SDL_VERSION}/SDL3-devel-{SDL_VERSION}-mingw.tar.gz')


def find_clang():
    """llvm-mingw's bin folder: LLVM_MINGW, PATH, or winget's package."""
    if os.environ.get('LLVM_MINGW'):
        return os.path.join(os.environ['LLVM_MINGW'], 'bin')
    found = shutil.which('x86_64-w64-mingw32-clang')
    if found:
        return os.path.dirname(found)
    pkgs = os.path.expandvars(
        r'%LOCALAPPDATA%\Microsoft\WinGet\Packages')
    hits = sorted(glob.glob(os.path.join(
        pkgs, 'MartinStorsjo.LLVM-MinGW.UCRT*', 'llvm-mingw-*', 'bin')))
    if not hits:
        raise SystemExit('llvm-mingw not found: winget install '
                         'MartinStorsjo.LLVM-MinGW.UCRT')
    return hits[-1]


def sdl_fetch():
    """Downloads and unpacks the SDL3 MinGW release once."""
    if os.path.exists(os.path.join(SDL_DIR, 'bin', 'SDL3.dll')):
        return
    dl = os.path.join(ROOT, 'build', 'dl')
    os.makedirs(dl, exist_ok=True)
    tgz = os.path.join(dl, 'sdl3.tar.gz')
    print('fetching', SDL_URL, flush=True)
    urllib.request.urlretrieve(SDL_URL, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(dl, filter='data')


# Baseline x86-64, as on Linux: the game stalls after its first frame with
# -march=x86-64-v2 (docs/platforms/linux.md).
CPU = os.environ.get('XIV_CPU') or '-march=x86-64'

PORTABLE = [s for s in bp.PORTABLE if s not in (
    'runtime/portable/plat_posix.c', 'runtime/portable/sampler_posix.c',
    'platforms/macos/app_icon.m', 'platforms/linux/xivboot_linux.c',
    'host/xiv_discord.c')]
PORTABLE += ['runtime/portable/plat_win.c',
             'runtime/portable/sampler_win.c',
             'platforms/windows/xivboot_windows.c',
             'platforms/windows/discord_none.c']

HOST = [s for s in bp.HOST if '/gfx/' not in s]
GFX_SOURCES = {
    'd3d11': ['sm_hlsl.c', 'gfx9_d3d11.c'],
    'd3d12': ['sm_hlsl.c', 'gfx9_d3d12.c'],
    'vulkan': ['sm_glsl.c', 'gfx9_vulkan.c'],
    'gl': ['sm_glsl.c', 'gfx9_gl.c'],
    'null': ['gfx9_null.c'],
}
if GFX not in GFX_SOURCES:
    raise SystemExit(f'XIV_GFX={GFX}: not a back end for Windows')
HOST += ['runtime/portable/gfx/' + f for f in GFX_SOURCES[GFX]]
GFX_LIBS = {
    'd3d11': ['-ld3d11', '-ldxgi', '-ld3dcompiler', '-ldxguid'],
    'd3d12': ['-ld3d12', '-ldxgi', '-ld3dcompiler', '-ldxguid'],
    'vulkan': ['-lvulkan-1'],
    'gl': ['-lopengl32'],
    'null': [],
}[GFX]
SYS_LIBS = ['-lpthread', '-lws2_32', '-lsynchronization', '-lwinmm', '-lole32',
            '-luuid', '-lshell32', '-lbcrypt', '-ladvapi32']


def configure():
    """Points build_posix's shared steps at Windows' compiler and flags."""
    bindir = find_clang()
    os.environ['PATH'] = bindir + os.pathsep + os.environ['PATH']
    bp.CPU = CPU
    bp.CFLAGS = ['-O2', CPU, '-std=gnu11', '-g', '-gcodeview',
                 '-D_WIN32_WINNT=0x0A00', '-DWIN32_LEAN_AND_MEAN',
                 '-DRT_GUEST_WINDOW', '-DRT_GUEST_FIXED=0x20000000000ull',
                 '-fno-strict-aliasing'] + sum(
                     (['-I', d] for d in bp.INCLUDE_DIRS), []) + ['-I',
                                                                bp.GEN]
    bp.GEN_FLAGS = ['-O3', CPU, '-flto=thin', '-w', '-DRT_WIDE_EA']
    bp.PORTABLE = PORTABLE
    bp.HOST = HOST


def sdl_cflags():
    return ['-I' + os.path.join(SDL_DIR, 'include')]


def link_flags(cache):
    return ['-fuse-ld=lld', '-Wl,--thinlto-cache-dir=' + cache,
            f'-Wl,--thinlto-jobs={bp.JOBS}', '-Wl,--stack,8388608',            # the guest window sits at 2 TB; the image stays low
            '-Wl,--image-base,0x140000000']


def copy_dlls(out_dir):
    shutil.copy2(os.path.join(SDL_DIR, 'bin', 'SDL3.dll'), out_dir)


def exe_ico(exe):
    """The exe's own icon as .ico bytes, or None when it has none.

    The RT_GROUP_ICON and RT_ICON resources are put back together, as
    build_posix.exe_icns does for the Mac.
    """
    import struct
    import pefile
    pe = pefile.PE(exe, fast_load=True)
    pe.parse_data_directories(directories=[
        pefile.DIRECTORY_ENTRY['IMAGE_DIRECTORY_ENTRY_RESOURCE']])
    if not hasattr(pe, 'DIRECTORY_ENTRY_RESOURCE'):
        return None
    types = {t.id: t for t in pe.DIRECTORY_ENTRY_RESOURCE.entries}
    if 14 not in types or 3 not in types:
        return None

    def data(tid, name=None):
        for e in types[tid].directory.entries:
            if name is None or e.id == name:
                d = e.directory.entries[0].data.struct
                return pe.get_data(d.OffsetToData, d.Size)
        return b''
    grp = data(14)
    n = struct.unpack_from('<H', grp, 4)[0]
    images = [data(3, struct.unpack_from('<H', grp, 6 + 14 * i + 12)[0])
              for i in range(n)]
    ico = bytearray(struct.pack('<HHH', 0, 1, n))
    off = 6 + 16 * n
    for i in range(n):
        ico += grp[6 + 14 * i:6 + 14 * i + 8] + struct.pack(
            '<II', len(images[i]), off)
        off += len(images[i])
    for d in images:
        ico += d
    return bytes(ico)


def app_icon(exe):
    """Compiles the game's icon into an object to link, as on the Mac.

    Returns [] when the exe has no icon, so the program keeps the default.
    Only a new icon or resource script runs windres again.
    """
    res = os.path.join(ROOT, 'build', 'xiv', 'res')
    os.makedirs(res, exist_ok=True)
    ico = exe_ico(exe)
    if not ico:
        print('no icon: %s has none' % os.path.basename(exe))
        return []
    path = os.path.join(res, 'app.ico')
    if not os.path.exists(path) or open(path, 'rb').read() != ico:
        with open(path, 'wb') as f:
            f.write(ico)
    rc = os.path.join(ROOT, 'platforms', 'windows', 'xivboot.rc')
    obj = os.path.join(res, 'xivboot_res.o')
    if (not os.path.exists(obj) or os.path.getmtime(obj) <
            max(os.path.getmtime(path), os.path.getmtime(rc))):
        bp.run(['x86_64-w64-mingw32-windres', '-I', res, '-O', 'coff',
                '-i', rc, '-o', obj])
    return [obj]


def pgo_flags(pgo):
    """Returns the flags and folder for a --pgo build, as on POSIX.

    gen builds an instrumented program that writes build/pgo-win/*.profraw
    once XIV_PGO_FRAMES frames are drawn. use merges those and builds with
    them.
    """
    if not pgo:
        return [], 'build/xiv'
    prof_dir = os.path.join(ROOT, 'build', 'pgo-win').replace('\\', '/')
    if pgo == 'gen':
        os.makedirs(prof_dir, exist_ok=True)
        return ['-fprofile-generate=' + prof_dir], 'build/xiv-pgo'
    prof = prof_dir + '/merged.profdata'
    raws = glob.glob(os.path.join(prof_dir, '*.profraw'))
    if raws:
        bp.run(['llvm-profdata', 'merge', '-o', prof] + raws)
    if not os.path.exists(prof):
        raise SystemExit('--pgo use: no profile; run a --pgo gen build first')
    return ['-fprofile-use=' + prof, '-Wno-profile-instr-out-of-date',
            '-Wno-profile-instr-unprofiled'], 'build/xiv-pgouse'


def xivboot(exe, debug=False, opt='-O1', out=None, pgo=None):
    configure()
    sdl_fetch()
    if not os.path.exists(os.path.join(ROOT, bp.GEN, 'table.c')):
        bp.translate(exe)
    gen = sorted(os.path.relpath(p, ROOT).replace('\\', '/')
                 for p in glob.glob(os.path.join(ROOT, bp.GEN, '*.c')))
    sdl_libs = ['-L' + os.path.join(SDL_DIR, 'lib'), '-lSDL3']
    if not out:
        out = 'build/xivboot-dbg.exe' if debug else 'build/xivboot.exe'
    host = PORTABLE + HOST + ['host/xivboot.c']
    icon = app_icon(exe)
    if debug:
        objs = bp.compile_stale(gen, 'build/xiv-dbg/gen',
                                gen_flags=[opt, '-g', '-gcodeview', CPU,
                                           '-w'])
        objs += bp.compile_stale(host, 'build/xiv-dbg/obj', sdl_cflags())
        bp.run(['clang', '-o', out, '-g', '-fuse-ld=lld',
                '-Wl,--pdb=', '-Wl,--stack,8388608'] + objs + icon
               + sdl_libs + GFX_LIBS + SYS_LIBS)
    else:
        pflags, pdir = pgo_flags(pgo)
        objs = bp.compile_stale(gen, pdir + '/gen',
                                gen_flags=bp.GEN_FLAGS + pflags
                                + bp.reloc_flags(exe))
        objs += bp.compile_stale(host, 'build/xiv/obj', sdl_cflags())
        bp.run_lto(['clang', '-o', out, '-flto=thin', '-O3', CPU, '-g',
                    '-Wl,--pdb='] + pflags
                   + link_flags(pdir + '/lto-cache')
                   + objs + icon + sdl_libs + GFX_LIBS + SYS_LIBS,
                   pdir + '/lto-cache', len(gen))
    copy_dlls(os.path.join(ROOT, 'build'))
    print('built', out)


def below_normal():
    """Builds at below-normal priority, so servers on this PC keep up."""
    import ctypes
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)


def main():
    import argparse
    below_normal()
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('translate', 'xivboot'))
    ap.add_argument('--exe', required=True)
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--opt', default='-O1')
    ap.add_argument('--out', help='the program to write, under build/')
    ap.add_argument('--pgo', choices=('gen', 'use'),
                    help='profile-guided build: gen, play, then use')
    a = ap.parse_args()
    if a.step == 'translate':
        configure()
        bp.translate(a.exe)
    else:
        xivboot(a.exe, a.debug, a.opt, a.out, a.pgo)


if __name__ == '__main__':
    main()
