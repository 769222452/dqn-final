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
    cgroup = _read('/sys/fs/cgroup/memory.max')
    current = _read('/sys/fs/cgroup/memory.current')
    if cgroup and cgroup != 'max' and current:
        allowance = max(0, int(cgroup) - int(current))
        available = allowance if available is None else min(available, allowance)
    return available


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
