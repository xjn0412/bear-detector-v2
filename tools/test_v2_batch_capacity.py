"""Disposable 8-GPU batch4/GPU trial, then restore the formal training queue."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
import yaml
from optimize_v2_at_checkpoint import wait_until_exited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    work = Path(args.workdir).resolve()
    output = work / 'batch4-test'
    output.mkdir(exist_ok=True)

    def status(phase, **details):
        row = dict(phase=phase, **details)
        (output/'status.json').write_text(json.dumps(row, indent=2))
        print(json.dumps(row), flush=True)

    import torch
    checkpoint = work/'runs/L/last.pth'
    package = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    assert {'model', 'ema', 'optimizer', 'scaler'} <= package.keys()
    epoch = package['last_epoch'] + 1
    del package
    supervisor = int((work/'sequence.pid').read_text())
    owner = psutil.Process(supervisor)
    assert owner.uids().real == os.getuid()
    assert 'run_v2_coco_sequence.py' in ' '.join(owner.cmdline())
    assert os.getpgid(supervisor) == supervisor
    jobs = [owner, *owner.children(recursive=True)]
    profile = json.loads((work/'execution-profile.json').read_text())['environment']
    base = yaml.safe_load((work/'configs/L-g8-full.yml').read_text())
    status('stopping_formal_queue', preserved_epoch=epoch)
    try:
        os.killpg(supervisor, signal.SIGTERM)
        alive = wait_until_exited(jobs, 20)
        for process in alive:
            try:
                if os.getpgid(process.pid) == supervisor:
                    process.kill()
            except (psutil.NoSuchProcess, ProcessLookupError):
                pass
        if wait_until_exited(alive, 10):
            raise RuntimeError('Formal queue still active; refusing concurrent test')
        results = {}
        for micro in [4, 1]:
            cfg = dict(base)
            cfg['train_dataloader'] = dict(base['train_dataloader'], total_batch_size=8*micro)
            cfg['output_dir'] = str(output/f'disposable-b{micro}')
            config_path = output/f'L-b{micro}.yml'
            config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            report = output/f'b{micro}.json'
            report.unlink(missing_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
                       OMP_NUM_THREADS='4', CHANNELS_LAST='1', BEAR_PRECISION='auto',
                       BEAR_PRECISION_LOG=str(output/f'precision-b{micro}.json'), **profile)
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                       '--nproc_per_node=8', str(root/'tools/benchmark_v2_ddp.py'),
                       '--config', str(config_path), '--checkpoint', str(checkpoint),
                       '--output', str(report), '--accumulate', '1', '--warmup', '20',
                       '--steps', '40', '--restore-training-state', '--skip-validation']
            status('testing', images_per_gpu=micro, global_batch=8*micro)
            with (output/f'b{micro}.log').open('w') as log:
                child = subprocess.Popen(command, cwd=root, env=env, stdout=log,
                                         stderr=log, start_new_session=True)
                (output/'active-child.pid').write_text(str(child.pid))
                try:
                    code = child.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    code = -1
            if code == 0 and report.exists():
                results[str(micro)] = json.loads(report.read_text())
            else:
                tail = (output/f'b{micro}.log').read_text()[-10000:]
                results[str(micro)] = dict(passed=False, returncode=code,
                                          oom='out of memory' in tail.lower(), log_tail=tail)
            (output/'results.json').write_text(json.dumps(results, indent=2))
            if micro == 4 and not results['4'].get('passed'):
                break
        status('tests_complete', preserved_epoch=epoch,
               batch4_passed=results['4'].get('passed', False))
    finally:
        # Capacity tests never change the formal batch or save their updates.
        with (work/'sequence.log').open('a') as log:
            resumed = subprocess.Popen([sys.executable, '-u',
                str(root/'tools/run_v2_coco_sequence.py'), '--workdir', str(work),
                '--epochs', '100', '--patience', '20', '--warmup', '60', '--steps', '20'],
                cwd=root, stdout=log, stderr=log, start_new_session=True)
        status('formal_queue_relaunched', supervisor_pid=resumed.pid,
               preserved_epoch=epoch, formal_batch_unchanged=True)


if __name__ == '__main__':
    main()
