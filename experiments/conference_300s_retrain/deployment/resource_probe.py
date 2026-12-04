"""Read process limits without touching other jobs (Python 3.6+)."""
import json
import os
import platform
from pathlib import Path


def read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeError):
        return None


def main():
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    cgroup = {name: read(name) for name in (
        '/proc/self/cgroup', '/sys/fs/cgroup/cpu.max',
        '/sys/fs/cgroup/cpu/cpu.cfs_quota_us',
        '/sys/fs/cgroup/cpu/cpu.cfs_period_us',
        '/sys/fs/cgroup/cpuset.cpus.effective', '/sys/fs/cgroup/memory.max',
        '/sys/fs/cgroup/memory/memory.limit_in_bytes')}
    # Include the actual process cgroup and every ancestor: a parent limit can
    # be tighter than the Slurm leaf. Absence is reported, never invented.
    limits = []
    effective_quota = None
    v1_limits = []
    v1_quota = None
    for line in (read('/proc/self/cgroup') or '').splitlines():
        ident, controllers, path = line.split(':', 2)
        if ident == '0' and not controllers:
            candidate = Path('/sys/fs/cgroup') / path.lstrip('/')
            root = Path('/sys/fs/cgroup')
            while True:
                raw = read(str(candidate / 'cpu.max'))
                if raw:
                    limit, period = raw.split()
                    value = None if limit == 'max' else float(limit) / float(period)
                    limits.append({'path': str(candidate / 'cpu.max'), 'value': raw})
                    if value is not None:
                        effective_quota = value if effective_quota is None else min(effective_quota, value)
                if candidate == root:
                    break
                candidate = candidate.parent
                if root != candidate and root not in candidate.parents:
                    break
        if 'cpu' in controllers.split(','):
            for mount_line in (read('/proc/self/mountinfo') or '').splitlines():
                before, after = mount_line.split(' - ', 1)
                fields, details = before.split(), after.split()
                if details[0] != 'cgroup' or 'cpu' not in details[2].split(','):
                    continue
                mount_root, mountpoint = fields[3], Path(fields[4])
                if mount_root == '/':
                    relative = path.lstrip('/')
                elif path == mount_root:
                    relative = ''
                elif path.startswith(mount_root.rstrip('/') + '/'):
                    relative = path[len(mount_root):].lstrip('/')
                else:
                    continue
                candidate = mountpoint / relative
                while True:
                    quota = read(str(candidate / 'cpu.cfs_quota_us'))
                    period = read(str(candidate / 'cpu.cfs_period_us'))
                    if quota is not None and period is not None:
                        value = None if int(quota) < 0 else float(quota) / float(period)
                        v1_limits.append({'path': str(candidate), 'quota_us': quota, 'period_us': period})
                        if value is not None:
                            v1_quota = value if v1_quota is None else min(v1_quota, value)
                    if candidate == mountpoint:
                        break
                    candidate = candidate.parent
                    if mountpoint != candidate and mountpoint not in candidate.parents:
                        break
    result = {
        'hostname': platform.node(), 'python': platform.python_version(),
        'logical_cpu_count': os.cpu_count(), 'affinity': affinity,
        'affinity_count': len(affinity) if affinity is not None else None,
        'slurm': {k: os.environ.get(k) for k in (
            'SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'SLURM_JOB_CPUS_PER_NODE',
            'SLURM_JOB_NODELIST')},
        'threads': {k: os.environ.get(k) for k in (
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS')},
        'meminfo': read('/proc/meminfo'), 'cgroup': cgroup,
        'process_cgroup_limits': limits, 'effective_v2_cpu_quota': effective_quota,
        'process_cgroup_v1_limits': v1_limits, 'effective_v1_cpu_quota': v1_quota,
    }
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
