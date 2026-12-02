"""Report effective CPU/RAM/disk limits without assuming the advertised core count."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys


def _read(path):
    try:
        return Path(path).read_text(encoding='utf-8').strip()
    except OSError:
        return None


def _cpu_quota():
    text = _read('/sys/fs/cgroup/cpu.max')
    if text:
        limit, period = text.split()[:2]
        if limit != 'max':
            return max(1, int(int(limit) / int(period)))
    quota = _read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
    period = _read('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
    if quota and period and int(quota) > 0:
        return max(1, int(int(quota) / int(period)))
    return None


def _memory_available():
    if sys.platform == 'win32':
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('memory_load', ctypes.c_ulong),
                        ('total_phys', ctypes.c_ulonglong), ('avail_phys', ctypes.c_ulonglong),
                        ('total_page', ctypes.c_ulonglong), ('avail_page', ctypes.c_ulonglong),
                        ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong),
                        ('avail_extended_virtual', ctypes.c_ulonglong)]
        info = Memory()
        info.length = ctypes.sizeof(Memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            return int(info.avail_phys)
        return None
    mem = _read('/proc/meminfo')
    available = None
    if mem:
        for line in mem.splitlines():
            if line.startswith('MemAvailable:'):
                available = int(line.split()[1]) * 1024
                break
    for limit_path, current_path in (
            ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
            ('/sys/fs/cgroup/memory/memory.limit_in_bytes',
             '/sys/fs/cgroup/memory/memory.usage_in_bytes')):
        cgroup = _read(limit_path)
        current = _read(current_path)
        if cgroup and cgroup != 'max' and current:
            cap = int(cgroup)
            # cgroup v1 uses a near-2**63 sentinel for "unlimited".
            if cap < 1 << 60:
                allowance = max(0, cap - int(current))
                available = allowance if available is None else min(available, allowance)
    return available


def parent_resident_bytes():
    """Current parent RSS, including the chain and its Python/logging state."""
    status = _read('/proc/self/status')
    if status:
        for line in status.splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    return None


def memory_preflight(workers, worker_peak_bytes, available_bytes,
                     parent_bytes=None, reserve_bytes=268435456):
    """Fail closed before increasing load, using measured worker and current RAM.

    Available memory already excludes the resident parent. Counting it again
    provides a conservative buffer for Python, process launch and evidence I/O.
    """
    workers = int(workers)
    if workers < 1:
        raise ValueError('Worker count must be positive')
    if worker_peak_bytes is None or int(worker_peak_bytes) <= 0:
        parent = int(parent_bytes or 0)
        required = parent + int(reserve_bytes)
        safe = (workers == 1 and available_bytes is not None and
                required <= .75 * int(available_bytes))
        return dict(safe=bool(safe),
                    status='UNMEASURED_SINGLE_WORKER_ONLY' if safe else 'INSUFFICIENT_UNMEASURED_MEMORY',
                    workers=workers, worker_peak_bytes=worker_peak_bytes,
                    parent_bytes=parent, reserve_bytes=int(reserve_bytes),
                    available_bytes=available_bytes, required_bytes=required,
                    usable_fraction=.75)
    if available_bytes is None or int(available_bytes) <= 0:
        return dict(safe=False, status='MEMORY_AVAILABILITY_UNKNOWN',
                    workers=workers, worker_peak_bytes=int(worker_peak_bytes),
                    available_bytes=available_bytes, required_bytes=None)
    parent = int(parent_bytes or 0)
    required = int(worker_peak_bytes) * workers + parent + int(reserve_bytes)
    safe = required <= .75 * int(available_bytes)
    return dict(safe=bool(safe), status='PASS' if safe else 'INSUFFICIENT_MEMORY',
                workers=workers, worker_peak_bytes=int(worker_peak_bytes),
                parent_bytes=parent, reserve_bytes=int(reserve_bytes),
                available_bytes=int(available_bytes), required_bytes=required,
                usable_fraction=.75)


def limits(out, cpu_budget=64):
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    logical = os.cpu_count() or 1
    quota = _cpu_quota()
    available = min(v for v in (logical, affinity, quota, int(cpu_budget)) if v is not None)
    disk_path = Path(out).resolve()
    while not disk_path.exists():
        if disk_path == disk_path.parent:
            raise FileNotFoundError(f'No existing parent for output path: {out}')
        disk_path = disk_path.parent
    usage = shutil.disk_usage(disk_path)
    return dict(logical_cpus=logical, affinity_cpus=affinity, cgroup_quota_cpus=quota,
                cpu_budget=int(cpu_budget), effective_cpu_limit=available,
                memory_available_bytes=_memory_available(), disk_free_bytes=usage.free,
                disk_total_bytes=usage.total)


def thread_report():
    from threadpoolctl import threadpool_info
    info = threadpool_info()
    bad = [dict(internal_api=row.get('internal_api'), num_threads=row.get('num_threads'))
           for row in info if row.get('num_threads') != 1]
    if bad:
        raise RuntimeError('V4R numerical libraries exceed one thread per worker: '+str(bad))
    return info
