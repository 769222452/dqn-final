"""Optional C code generation for numeric CasADi evaluations.

The generated C evaluates the identical CasADi expression graph that the MX
virtual machine would evaluate. It is compiled without fast-math and without
floating-point contraction so IEEE double results stay identical.

Set CERTIFIED_FLIGHT_CODEGEN=0 to use the MX virtual machine; CERTIFIED_FLIGHT_CC
selects the C compiler. Compiled libraries are cached in <repository>/.cache/codegen.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import casadi as ca

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'.cache'/'codegen'
FLAGS = ('-O1', '-fno-fast-math', '-ffp-contract=off', '-shared')
_BUNDLED = Path('C:/Program Files/CodeBlocks/MinGW/bin/gcc.exe')
_LOADED: dict[str, ca.Function] = {}
_LOCK = threading.Lock()
_FAILURES: list[str] = []


def enabled() -> bool:
    return os.environ.get('CERTIFIED_FLIGHT_CODEGEN', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def compiler() -> str | None:
    found = os.environ.get('CERTIFIED_FLIGHT_CC') or shutil.which('gcc')
    if found is None and _BUNDLED.is_file():
        found = str(_BUNDLED)
    return found


def require_compiled() -> bool:
    """Opt-in strict mode for scientific runs that preregister the C backend."""
    return os.environ.get('CERTIFIED_FLIGHT_REQUIRE_COMPILED', '0') == '1'


@lru_cache(maxsize=8)
def toolchain_identity(cc: str) -> dict:
    result = subprocess.run([cc, '--version'], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=30, check=True)
    return dict(compiler=str(Path(cc).resolve()), version=result.stdout.splitlines()[0],
                machine=platform.machine(), platform=platform.platform(),
                casadi=ca.__version__, flags=list(FLAGS))


def compile_function(fn: ca.Function) -> ca.Function:
    """Return a compiled equivalent of ``fn``, or ``fn`` itself when unavailable.

    The cache key binds generated C, compiler version/path, architecture,
    CasADi version and flags. A different binary platform cannot reuse it.
    """
    if not enabled():
        if require_compiled():
            raise RuntimeError('Compiled CasADi backend required but codegen is disabled')
        return fn
    cc = compiler()
    if cc is None:
        _FAILURES.append(f'{fn.name()}: no C compiler')
        if require_compiled():
            raise RuntimeError(_FAILURES[-1])
        return fn
    name = fn.name()
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        build = Path(tempfile.mkdtemp(prefix='gen_', dir=CACHE))
        try:
            gen = ca.CodeGenerator(name+'.c')
            gen.add(fn)
            gen.generate(str(build)+os.sep)
            source = build/(name+'.c')
            identity = toolchain_identity(cc)
            digest = hashlib.sha256(source.read_bytes()+repr(identity).encode('utf-8')).hexdigest()[:24]
            library = CACHE/(f'{name}_{digest}'+('.dll' if os.name == 'nt' else '.so'))
            with _LOCK:
                if digest in _LOADED:
                    return _LOADED[digest]
                if not library.exists():
                    candidate = build/('lib'+('.dll' if os.name == 'nt' else '.so'))
                    command = [cc, *FLAGS, str(source), '-o', str(candidate)]
                    if os.name != 'nt':
                        command.insert(1, '-fPIC')
                    env = dict(os.environ, PATH=str(Path(cc).parent)+os.pathsep+os.environ.get('PATH', ''))
                    subprocess.run(command, env=env, check=True, capture_output=True, timeout=1800)
                    try:
                        os.replace(candidate, library)  # atomic; parallel workers may race
                    except OSError:
                        if not library.exists():
                            raise
                compiled = ca.external(name, str(library))
                _LOADED[digest] = compiled
                return compiled
        finally:
            shutil.rmtree(build, ignore_errors=True)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        _FAILURES.append(f'{name}: {exc!r}')
        if require_compiled():
            raise RuntimeError('Required compiled CasADi backend failed: '+_FAILURES[-1]) from exc
        return fn
