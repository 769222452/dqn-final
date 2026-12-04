"""Identity-bound, resumable full retraining followed by frozen evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.conference_300s_2089 import common


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def exclusive_run(path):
    """OS-released lock, so a dead process cannot leave a permanent stale lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('Another pipeline owns this output directory') from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError('Another pipeline owns this output directory') from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


class Supervisor:
    def __init__(self, out):
        self.out = Path(out)
        self.children = set()
        self.mutex = threading.Lock()
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()
        with self.mutex:
            children = list(self.children)
        for child in children:
            if child.poll() is None:
                if os.name == 'posix':
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == 'posix':
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                child.wait()

    def run(self, name, command):
        if self.cancelled.is_set():
            raise RuntimeError('Pipeline cancelled')
        folder = self.out / 'stages' / name
        folder.mkdir(parents=True, exist_ok=True)
        state_file = folder / 'state.json'
        old = json.loads(state_file.read_text()) if state_file.exists() else {}
        if old.get('status') == 'FAILED':
            raise RuntimeError('Prior stage failure requires review; no automatic retry: ' + name)
        # Even a completed stage is invoked to revalidate its immutable receipts.
        attempt = uuid.uuid4().hex
        started = time.perf_counter()
        state = {'stage': name, 'status': 'RUNNING', 'started_utc': now(),
                 'command': [str(x) for x in command], 'attempt': attempt,
                 'previous_wall_s': old.get('total_wall_s', 0.)}
        common.write_json(state_file, state)
        logfile = folder / (attempt + '.log')
        print(now(), 'START', name, str(logfile), flush=True)
        try:
            with logfile.open('wb') as log:
                with self.mutex:
                    if self.cancelled.is_set():
                        raise RuntimeError('Pipeline cancelled before launch')
                    child = subprocess.Popen([str(x) for x in command], cwd=ROOT,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name == 'posix')
                    self.children.add(child)
                try:
                    code = child.wait()
                finally:
                    with self.mutex:
                        self.children.discard(child)
            state.update(exit_code=code, log=str(logfile), ended_utc=now(),
                         wall_s=time.perf_counter()-started)
            state['total_wall_s'] = state['previous_wall_s'] + state['wall_s']
            state['status'] = ('COMPLETE' if code == 0 else
                               'INTERRUPTED' if self.cancelled.is_set() else 'FAILED')
            common.write_json(state_file, state)
            common.write_json(folder / (attempt + '.json'), state)
            if code:
                raise RuntimeError('%s failed (exit %d); see %s' % (name, code, logfile))
            print(now(), 'COMPLETE', name, 'wall_s=%.2f' % state['wall_s'], flush=True)
        except BaseException:
            if state['status'] == 'RUNNING':
                state.update(status='INTERRUPTED' if self.cancelled.is_set() else 'FAILED',
                             ended_utc=now(), traceback=traceback.format_exc(),
                             wall_s=time.perf_counter()-started)
                state['total_wall_s'] = state['previous_wall_s'] + state['wall_s']
                common.write_json(state_file, state)
                common.write_json(folder / (attempt + '.json'), state)
            raise


def require_qualified(model):
    result = json.loads((model.parent / 'stage_result.json').read_text())
    report = json.loads((model.parent / 'qualification/AB_metrics.json').read_text())
    if result['status'] != 'COMPLETE' or not report.get('qualification_passed') or \
            result['model_sha256'] != common.sha256(model):
        raise RuntimeError('Fresh model failed qualification or changed bytes')


def run(args):
    out = args.out.resolve()
    if ROOT not in out.parents:
        raise ValueError('Output must be inside the new source tree for qualification provenance')
    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    if args.workers != 48 or protocol['resources'] != {
            'cpus': 48, 'concurrent_training_runs': 2, 'workers_per_training_run': 24,
            'blas_threads': 1}:
        raise ValueError('Frozen resource allocation differs')
    if not args.source_results.is_dir():
        raise ValueError('Previous development source-results directory is missing')
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_run(out / 'pipeline.lock'):
        common.bind_identity(out / 'identity.json', common.identity(args.protocol, args.scenarios))
        state_file = out / 'PIPELINE.json'
        prior = json.loads(state_file.read_text()) if state_file.exists() else {}
        if prior.get('status') == 'FAILED':
            raise RuntimeError('Pipeline previously failed; evidence retained, no automatic retry')
        started = time.perf_counter()
        state = {'status': 'RUNNING', 'started_utc': now(), 'pid': os.getpid(),
                 'workers': 48, 'prior_wall_s': prior.get('total_wall_s', 0.)}
        common.write_json(state_file, state)
        supervisor = Supervisor(out)
        def interrupt(signum, frame):
            supervisor.cancel()
            raise KeyboardInterrupt('Received signal %d' % signum)
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        python = [sys.executable, '-B']
        base = ROOT / 'experiments/conference_300s_2089'
        model = out / 'surrogate/controller.npz'
        policy = python + [base / 'policy_stage.py']
        options = ['--protocol', args.protocol, '--scenarios', args.scenarios,
                   '--model', model, '--out', out]
        try:
            supervisor.run('tests', python + ['-m', 'pytest', '-q', '--import-mode=importlib',
                base / 'tests', ROOT / 'experiments/conference_retrain/tests', ROOT / 'tests/test_learning.py',
                ROOT / 'tests/test_certified_flight.py', ROOT / 'tests/test_aoa_objective.py',
                ROOT / 'tests/test_aoa_surrogate.py'])
            if (out / 'INHERITED.json').exists():
                from experiments.conference_300s_2089.resume_budget import verify_inheritance
                verify_inheritance(out, args.protocol, args.scenarios)
                print(now(), 'REUSE_VERIFIED_PROXY_FROM_BUDGET_PARENT', str(model.resolve()), flush=True)
            else:
                supervisor.run('surrogate', python + [base / 'surrogate_stage.py',
                    '--protocol', args.protocol, '--source-results', args.source_results,
                    '--out', model.parent, '--workers', 48])
            require_qualified(model)
            supervisor.run('certified_smoke', policy + ['smoke'] + options + ['--workers', 2])
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = []
                for seed in protocol['seeds']:
                    for mode in protocol['modes']:
                        futures.append(pool.submit(supervisor.run, 'train_%s_s%d' % (mode, seed),
                            policy + ['train'] + options + ['--seed', seed, '--mode', mode, '--workers', 24]))
                try:
                    for future in as_completed(futures):
                        future.result()
                except BaseException:
                    supervisor.cancel()
                    for future in futures:
                        future.cancel()
                    raise
            supervisor.run('freeze', policy + ['freeze'] + options + ['--workers', 1])
            if not (out / 'FROZEN.json').is_file():
                raise RuntimeError('No frozen manifest; evaluation forbidden')
            supervisor.run('evaluation', policy + ['evaluate'] + options + ['--workers', 48])
            supervisor.run('report', python + [base / 'report.py', '--out', out,
                '--protocol', args.protocol, '--scenarios', args.scenarios])
            state['status'] = 'COMPLETE'
        except KeyboardInterrupt:
            supervisor.cancel()
            state.update(status='INTERRUPTED', traceback=traceback.format_exc())
            raise
        except BaseException:
            supervisor.cancel()
            state.update(status='FAILED', traceback=traceback.format_exc())
            raise
        finally:
            state.update(ended_utc=now(), invocation_wall_s=time.perf_counter()-started)
            state['total_wall_s'] = state['prior_wall_s'] + state['invocation_wall_s']
            common.write_json(state_file, state)
            print(now(), state['status'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'scenarios', 'source-results', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--workers', type=int, default=48)
    args = parser.parse_args()
    for key in ('protocol', 'scenarios', 'source_results'):
        setattr(args, key, getattr(args, key).resolve())
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    run(args)


if __name__ == '__main__':
    main()
