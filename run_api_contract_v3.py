#!/usr/bin/env python3
"""GPU 0–6 only; S0 -> strict gate -> S1, restoring the temporary keeper on idle exit."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path('/mnt/tidalfs-awsea01-ren/dataset/pevek/haishan/sz/hz/rsi_fw01')
OUT = ROOT / 'api_contract_v3'
GPUS = '0,1,2,3,4,5,6'

def identity(pid):
    fields = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
    return dict(pid=pid, start_ticks=fields[19], boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())

def write(name, obj):
    p = OUT / name
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2)); tmp.replace(p)

def state(phase, **kw):
    write('PIPELINE.json' if '--stages' in sys.argv else 'WRAPPER_STATE.json',
          dict(phase=phase, **identity(os.getpid()), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kw))

def gate(smoke):
    controls = list(smoke.get('other_arms', {}).values())
    return (smoke.get('pass') is True and smoke.get('E0_sessions') == 8
            and smoke.get('E0_usable', 0) >= 3
            and {x.get('arm') for x in controls} == {'script', 'shorten'}
            and len(controls) == 2
            and all(x.get('buildable') is True and x.get('usable') is True for x in controls))

def stages():
    state('s0_running')
    rc = subprocess.call(['bash', 'scripts/fw01/lite_s0_contract_v3.sh'])
    if rc:
        state('s0_failed', exit_code=rc); return rc
    smoke = json.loads((OUT / 's0_editor/editor_smoke.json').read_text())
    if not gate(smoke):
        state('s0_gate_failed', s0_smoke=smoke); return 2
    state('s1_running', s0_smoke=smoke)
    rc = subprocess.call(['bash', 'scripts/fw01/lite_s1_contract_v3.sh'])
    state('s1_complete' if rc == 0 else 's1_failed', exit_code=rc)
    return rc

def wait_identity(rec, timeout_ms=20000):
    p = Path(f"/proc/{rec['pid']}/stat")
    if not p.exists(): return
    now = identity(rec['pid'])
    assert now['start_ticks'] == str(rec['start_ticks']), 'PID reuse'
    assert rec.get('boot_id', now['boot_id']) == now['boot_id'], 'boot changed'
    if p.read_text().split(') ', 1)[1].split()[0] == 'Z': return
    fd = os.pidfd_open(rec['pid'])
    try:
        poll = select.poll(); poll.register(fd, select.POLLIN)
        assert poll.poll(timeout_ms), 'keeper stop timeout'
    finally:
        os.close(fd)

def main():
    OUT.mkdir(exist_ok=True)
    if '--stages' in sys.argv: return stages()
    lock = open(ROOT / 's0.lock', 'a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write('API_CONTRACT_V3_LAUNCH.json', dict(**identity(os.getpid()),
          started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpus=GPUS,
          log=str(OUT / 'pipeline.log'), script=str(Path(__file__).resolve())))
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    ids = {u.strip() for line in raw.splitlines() for i, u in [line.split(',')] if int(i) < 7}
    assert len(ids) == 7
    def apps():
        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'], text=True, timeout=10)
        return [(int(p), u.strip()) for line in raw.splitlines() for p, u in [line.split(',')] if u.strip() in ids]
    keeper = ROOT / 'temporary_keeper'
    legacy = Path('/mnt/tidalfs-awsea01-ren/dataset/pevek/haishan/sz/looprl/trials/1271147/keeper')
    child = None
    stopped_keeper = False
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        assert sys.version_info[:3] == (3, 11, 17), sys.version
        assert 'RESULT: OK' in (ROOT / 'logs/environment.log').read_text()
        assert 'done' in (ROOT / 'logs/models-prefetch.log').read_text()
        assert b'gpu_keeper.py' in Path('/proc/1/cmdline').read_bytes()
        assert (legacy / 'PAUSE').stat().st_ino == json.loads((ROOT / 'KEEPER_PAUSE_OWNER.json').read_text())['inode']
        assert json.loads((legacy / 'status.json').read_text())['worker_pid'] is None
        (OUT / 's0').mkdir(exist_ok=True)
        for name in ('budget.json', 'calibration.json', 'calibration.md', 'gen_m0_meta.json'):
            shutil.copy2(ROOT / 'api_contract_v1/s0' / name, OUT / 's0' / name)
        state('stopping_temporary_keeper')
        (keeper / 'STOP').touch(); stopped_keeper = True
        wait_identity(json.loads((keeper / 'guard_identity.json').read_text()))
        assert not apps(), 'GPU 0–6 has active work'
        mem = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
        assert all(int(m.strip()) == 0 for line in mem.splitlines() for i, m in [line.split(',')] if int(i) < 7), mem
        write('GPU_RELEASE.json', dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), memory=mem, apps=apps()))
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=GPUS, FW01_GPUS=GPUS, FW01_MODEL='qwen3-8b', RSI_API_CONTRACT_V2='1', RSI_API_CONTRACT_V3='1',
                   RSI_PYTHON=str(ROOT / 'environment/bin/python'), RSI_EVAL_PYTHON=str(ROOT / 'environment/bin/python'),
                   MODELS_DIR=str(ROOT / 'models'), HF_HOME=str(ROOT / 'cache/huggingface'), TMPDIR=str(ROOT / 'tmp'),
                   FW01_OUT=str(OUT), RUNS_DIR=str(ROOT / 'editor_contract_v3_runs'))
        state('s0_s1_running')
        cmd = ['unshare', '-rm', '--propagation', 'private', 'bash', '-c',
               'mount --bind "$1" "$1" && mount -o remount,bind,ro "$1" && exec "$2" "$3" --stages',
               'bash', str(ROOT / 'models'), str(ROOT / 'environment/bin/python'), str(Path(__file__).resolve())]
        with open(OUT / 'pipeline.log', 'a') as log:
            child = subprocess.Popen(cmd, cwd=ROOT / 'RSI', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write('CHILD.json', identity(child.pid))
            rc = child.wait()
        state('complete' if rc == 0 else 'failed', exit_code=rc)
        return rc
    except BaseException as e:
        state('failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait()
        try:
            if stopped_keeper and not apps():
                (keeper / 'STOP').unlink(missing_ok=True)
                with open(keeper / 'guard.log', 'a') as log:
                    p = subprocess.Popen(['python3', str(keeper / 'guard.py')], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                (keeper / 'guard_identity.json').write_text(json.dumps(identity(p.pid)))
                write('KEEPER_RESTORE.json', dict(action='started', **identity(p.pid)))
            else:
                write('KEEPER_RESTORE.json', dict(action='skipped', reason='GPU 0–6 work remains or keeper was not stopped'))
        except Exception as e:
            write('KEEPER_RESTORE_ERROR.json', dict(error=str(e)))

if __name__ == '__main__':
    # The controller and its stage subprocesses must survive QS exec disconnects.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    raise SystemExit(main())
