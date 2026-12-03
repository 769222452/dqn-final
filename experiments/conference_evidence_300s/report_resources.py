"""Observe current resources and archived timings, without a benchmark or flight."""
import argparse
import ctypes
from datetime import datetime, timezone
import os
from pathlib import Path
import platform

from common import BASE, HERE, ROOT, SCHEMA, evidence, read_json, write_output


def cgroup_observation():
    if not Path('/proc/self/cgroup').exists():
        return {'status': 'NOT_APPLICABLE', 'reason': 'No Linux /proc/self/cgroup'}
    memberships = Path('/proc/self/cgroup').read_text().splitlines()
    mounts = Path('/proc/self/mountinfo').read_text().splitlines()
    out = []
    for member in memberships:
        _, controllers, rel = member.split(':', 2)
        for mount in mounts:
            before, after = mount.split(' - ', 1)
            f = before.split()
            fs, _, opts = after.split()[:3]
            if fs not in ('cgroup', 'cgroup2'):
                continue
            if fs == 'cgroup' and not set(controllers.split(',')) & set(opts.split(',')):
                continue
            if fs == 'cgroup2' and controllers:
                continue
            mount_root = Path(f[3].replace('\\040', ' '))
            mount_point = Path(f[4].replace('\\040', ' '))
            try:
                path = mount_point / Path(rel).relative_to(mount_root)
            except ValueError:
                out.append({'membership': member, 'status': 'UNRESOLVED_CGROUP_NAMESPACE', 'mount_root': str(mount_root)})
                continue
            observations = []
            cursor = path
            while cursor.is_relative_to(mount_point):
                values = {}
                for name in ('cpu.max', 'cpuset.cpus.effective', 'memory.max', 'memory.current',
                             'cpu.cfs_quota_us', 'cpu.cfs_period_us', 'memory.limit_in_bytes'):
                    p = cursor/name
                    try:
                        if p.is_file():
                            values[name] = p.read_text().strip()
                    except OSError as exc:
                        values[name] = 'UNREADABLE:' + type(exc).__name__
                observations.append({'path': str(cursor), 'values': values})
                if cursor == mount_point:
                    break
                cursor = cursor.parent
            quotas, limits = [], []
            for ob in observations:
                v = ob['values']
                if 'cpu.max' in v and len(v['cpu.max'].split()) == 2:
                    q, t = v['cpu.max'].split()
                    if q.isdigit() and t.isdigit() and int(t) > 0:
                        quotas.append(int(q)/int(t))
                if v.get('cpu.cfs_quota_us', '').isdigit() and v.get('cpu.cfs_period_us', '').isdigit():
                    if int(v['cpu.cfs_period_us']) > 0:
                        quotas.append(int(v['cpu.cfs_quota_us'])/int(v['cpu.cfs_period_us']))
                for key in ('memory.max', 'memory.limit_in_bytes'):
                    if v.get(key, '').isdigit():
                        limits.append(int(v[key]))
            out.append({'membership': member, 'resolved_path': str(path), 'ancestor_limits': observations,
                        'readable_cpu_quota_min': min(quotas) if quotas else None,
                        'readable_memory_limit_min_bytes': min(limits) if limits else None})
    return {'memberships': memberships, 'resolved_controllers': out,
            'note': 'Only visible hierarchy; hidden ancestor quota cannot be verified'}


def current_resources():
    affinity, memory = None, None
    source = None
    if hasattr(os, 'sched_getaffinity'):
        affinity = sorted(os.sched_getaffinity(0))
        source = 'os.sched_getaffinity(0)'
    elif os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        if kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(system)):
            affinity = [i for i in range(ctypes.sizeof(process)*8) if process.value & (1 << i)]
            source = 'Windows GetProcessAffinityMask (current processor group)'
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ('total_physical', 'available_physical', 'total_page',
                'available_page', 'total_virtual', 'available_virtual', 'extended')]
        m = Memory()
        m.length = ctypes.sizeof(m)
        if kernel.GlobalMemoryStatusEx(ctypes.byref(m)):
            memory = {'host_total_bytes': m.total_physical, 'host_available_bytes': m.available_physical,
                      'source': 'GlobalMemoryStatusEx', 'job_limit_bytes': None}
    if memory is None and Path('/proc/meminfo').exists():
        fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        memory = {'host_total_kB': fields.get('MemTotal'), 'host_available_kB': fields.get('MemAvailable'),
                  'source': '/proc/meminfo (host view, not job allocation)', 'job_limit_bytes': None}
    return {'captured_at_utc': datetime.now(timezone.utc).isoformat(), 'platform': platform.platform(),
            'python': platform.python_version(), 'logical_cpu_count': os.cpu_count(),
            'process_affinity': affinity, 'affinity_source': source, 'memory': memory,
            'scheduler_environment_declarations': {k: os.environ.get(k) for k in (
                'SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'SLURM_JOB_CPUS_PER_NODE', 'SLURM_CPUS_ON_NODE',
                'SLURM_MEM_PER_CPU', 'SLURM_MEM_PER_NODE')},
            'thread_environment': {k: os.environ.get(k) for k in (
                'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
            'cgroup': cgroup_observation(), 'rental_specification': None,
            'benchmarked_throughput': None, 'workers_running_this_tool': 1,
            'scope': 'Local observation only; not a measurement of a remote 48/96-core job'}


def archived_timing():
    runs = []
    for path in sorted((ROOT/'experiments/improve/train_local').glob('*/state.json')):
        state = read_json(path)
        stages = {key: sum(h.get('wall_s', {}).get(key, 0.) for h in state['history'])
                  for key in ('branch', 'fit', 'candidates', 'total')}
        runs.append({'name': path.parent.name, 'evidence': evidence(path), 'seed': state['seed'],
                     'iterations': state['iteration'], 'accepted_rounds': sum(bool(h.get('accepted')) for h in state['history']),
                     'settings_worker_count': [s.get('workers') for s in state['settings']],
                     'stage_wall_seconds': stages,
                     'per_iteration': [{'iteration': h['iteration'], 'wall_s': h.get('wall_s'),
                                        'certified_steps': h.get('certified_steps')} for h in state['history']],
                     'note': 'branch includes prefix/alternatives; no separate baseline timing; candidates are training acceptance flights, not a fresh independent test'})
    flights = []
    for path in sorted((ROOT/'experiments/improve').rglob('summary.json')):
        try:
            d = read_json(path)
            flights.append({'evidence': evidence(path), 'flight_wall_s': d.get('wall_s'),
                            'recorded_stop': d.get('stop'), 'channels': d.get('channels'),
                            'fallback_steps': d.get('fallback_steps'),
                            'fallback_note': 'fallback_steps counts action != requested; not true-OCP count'})
        except (ValueError, OSError) as exc:
            flights.append({'path': path.relative_to(ROOT).as_posix(), 'read_error': str(exc)})
    return {'schema_version': SCHEMA, 'base_commit': BASE, 'training_runs': runs, 'flight_timing_records': flights,
            'phase_coverage': {'prefix': 'combined inside branch', 'baseline': 'not separately timed',
                               'labels': 'combined inside branch', 'fit': 'recorded',
                               'training_candidate_acceptance': 'recorded', 'independent_final_test': 'not separately identified',
                               'report_and_cleanup': 'unknown'},
            'full_experiment_wall_hours': None, 'future_ETA_hours': None,
            'allocated_core_hours': None, 'actual_CPU_hours': None, 'price': None,
            'wallclock_timeout_counts': None,
            'limitations': ['No load test executed; no 96-core throughput evidence.',
                            'Sum of flight times is not experiment makespan without scheduling data.',
                            'worker count times elapsed time is allocation, not measured CPU time.',
                            'Current V4R benchmark limits are not part of this historical branch.',
                            'Missing timeout counters do not imply zero timeouts.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE/'reports')
    a = p.parse_args()
    resources, timing = current_resources(), archived_timing()
    write_output(a.out, 'RESOURCE_OBSERVATION.json', resources)
    write_output(a.out, 'BUDGET_COVERAGE.json', timing)
    lines = ['# 资源及历史计时', '', '仅本机只读观测，未运行性能负载或云作业。未验证 96 核吞吐。', '',
             '| 训练归档 | 迭代 | 采纳 | 分支阶段墙钟/s | 拟合/s | 候选飞行/s | 迭代总墙钟/s |', '|---|---:|---:|---:|---:|---:|---:|']
    for run in timing['training_runs']:
        t = run['stage_wall_seconds']
        lines.append(f"| {run['name']} | {run['iterations']} | {run['accepted_rounds']} | {t['branch']:.2f} | {t['fit']:.2f} | {t['candidates']:.2f} | {t['total']:.2f} |")
    lines += ['', '分支计时没有拆开前缀、基线和替代后缀；总项目墙钟、CPU 核时、价格和新任务 ETA 均为 unknown。',
              '模型存在墙钟预算，改变机器或负载可能影响超时路径；本工具不宣称跨硬件逐位等价。', '']
    write_output(a.out, 'RESOURCE_REPORT_ZH.md', '\n'.join(lines))
    print('Resource observation written:', a.out)


if __name__ == '__main__':
    main()
