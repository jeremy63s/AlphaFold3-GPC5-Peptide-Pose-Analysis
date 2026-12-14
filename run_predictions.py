"""Serial prediction runner: linker+GAG condition first, then the no-linker backfill.

Resumable and idempotent. Holds an exclusive lock, never overwrites an existing
output directory, and waits for other GPU work rather than competing with it.
Each finished job is verified for 5 samples, finite scores and expected chain IDs.

Run:
    python run_predictions.py --run-dir <dir> --model-dir <dir>
    python run_predictions.py --run-dir <dir> --model-dir <dir> --pilot
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

IMAGE = 'local/alphafold3:20261207-1540398'
EXPECTED_IMAGE = 'sha256:44405414309e5b7da2a8f2a3f7a98c20aedc4c62b955fa01a071f1531103fa60'
EXPECTED_CHEMISTRY = '6e6ca24dd0926177b8830053f48806c7cf552e95d8cfb1873d50d8507f13997b'
ORDER = ['linkergags-v1', 'shortgags-v1-backfill']
EXPECTED_CHAINS = {'linkergags-v1': ['A', 'B', 'C', 'D', 'E'],
                   'shortgags-v1-backfill': ['A', 'B', 'C', 'D']}
GPU_WAIT_SECONDS = 300
GPU_WAIT_MAX = 48
JOB_TIMEOUT_SECONDS = 5400
CONTAINER_PREFIX = 'af3-linkergags-'

# Inference settings; identical to the parent no-linker condition.
BUCKET = 1024
NUM_RECYCLES = 10
NUM_DIFFUSION_SAMPLES = 5

ROOT = None
MODEL_DIR = None


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(state):
    state['updated_utc'] = stamp()
    tmp = ROOT/'state.json.tmp'
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(ROOT/'state.json')


def check_output(job):
    """Verify one finished job: 5 complete samples with finite, in-range scores."""
    output = ROOT/'outputs'/job['job_name']
    scores = []
    for i in range(NUM_DIFFUSION_SAMPLES):
        sample = output/f'seed-{job["seed"]}_sample-{i}'
        cifs = list(sample.glob('*_model.cif'))
        summaries = list(sample.glob('*_summary_confidences.json'))
        full = [p for p in sample.glob('*_confidences.json')
                if not p.name.endswith('_summary_confidences.json')]
        assert len(cifs) == len(summaries) == len(full) == 1, ('Incomplete sample', i)
        s = json.loads(summaries[0].read_text())
        assert math.isfinite(s['ranking_score']) and math.isfinite(s['ptm'])
        assert 0 <= s['ptm'] <= 1
        assert s['chain_ids'] == EXPECTED_CHAINS[job['condition']], s['chain_ids']
        scores.append({'sample': i,
                       'ranking_score': s['ranking_score'],
                       'protein_peptide_pair_iptm': s['chain_pair_iptm'][0][1]})
    return {'samples': scores}


def our_containers():
    return subprocess.check_output(
        ['docker', 'ps', '--filter', f'name={CONTAINER_PREFIX}', '--format', '{{.Names}}'],
        text=True).split()


def gpu_busy():
    """Any GPU compute process blocks this runner, including an orphaned container."""
    compute = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    return len([line for line in compute.splitlines() if line.strip().isdigit()])


def adopt_finished(jobs, state):
    """Count any complete, valid output as done instead of repeating inference."""
    adopted = []
    for job in jobs:
        if job['job_name'] in state['completed']:
            continue
        out_dir = ROOT/'outputs'/job['job_name']
        if not out_dir.exists():
            continue
        verified = check_output(job)
        state['completed'].append(job['job_name'])
        state['runs'].append({'job_name': job['job_name'], 'condition': job['condition'],
                              'group': job['group'], 'seed': job['seed'], 'samples': 5,
                              'wall_seconds': None, 'model_inference_seconds': None,
                              'timing_note': 'adopted from an earlier run; timing not recorded',
                              'verified': verified, 'completed_utc': stamp()})
        adopted.append(job['job_name'])
    if adopted:
        state.update(samples_completed=5*len(state['completed']),
                     jobs_completed=len(state['completed']), adopted_outputs=adopted)
        save(state)
    return adopted


def run_job(job, state):
    path = ROOT/'inputs'/job['input_filename']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == job['input_sha256']
    out_dir = ROOT/'outputs'/job['job_name']
    assert not out_dir.exists(), 'Existing partial output: review rather than overwrite'

    waited = 0
    while gpu_busy():
        if waited >= GPU_WAIT_MAX:
            state.update(stage='waiting_for_gpu_idle', gpu_wait_cycles=waited)
            save(state)
            return 'gpu_busy'
        state.update(stage='waiting_for_gpu_idle', gpu_wait_cycles=waited,
                     other_compute_processes=gpu_busy())
        save(state)
        time.sleep(GPU_WAIT_SECONDS)
        waited += 1

    container = CONTAINER_PREFIX + job['group'].lower() + '-' + str(job['seed'])
    state.update(stage='batch_running', worker_pid=os.getpid(),
                 current_job=job['job_name'], current_condition=job['condition'],
                 current_container=container, current_seed=job['seed'],
                 current_started_utc=stamp(),
                 configuration={'bucket': BUCKET, 'recycles': NUM_RECYCLES,
                                'samples': NUM_DIFFUSION_SAMPLES,
                                'MSAs_templates': 'archived per-job, unchanged',
                                'network': 'none', 'console_logging': 'none'})
    save(state)
    command = [
        'docker', 'run', '--rm', '--name', container, '--network=none', '--log-driver=none',
        '--gpus', 'all', '--user', f'{os.getuid()}:{os.getgid()}', '--cpus=12', '--shm-size=2g',
        '-e', 'HOME=/tmp/af3-home', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'XLA_PYTHON_CLIENT_PREALLOCATE=false', '-e', 'XLA_CLIENT_MEM_FRACTION=0.8',
        '-e', 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false',
        '--mount', f'type=bind,src={ROOT}/inputs,dst=/study/inputs,readonly',
        '--mount', f'type=bind,src={ROOT}/chemistry,dst=/study/chemistry,readonly',
        '--mount', f'type=bind,src={MODEL_DIR},dst=/models,readonly',
        '--mount', f'type=bind,src={ROOT}/outputs,dst=/outputs',
        '--mount', f'type=bind,src={ROOT}/cache,dst=/cache',
        '--entrypoint', '/alphafold3_venv/bin/python', IMAGE, 'run_alphafold.py',
        '--json_path=/study/inputs/' + job['input_filename'],
        '--model_dir=/models', '--output_dir=/outputs', '--run_data_pipeline=false',
        f'--buckets={BUCKET}', f'--num_recycles={NUM_RECYCLES}',
        f'--num_diffusion_samples={NUM_DIFFUSION_SAMPLES}',
        '--jax_compilation_cache_dir=/cache']
    started = time.monotonic()
    try:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=JOB_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker', 'stop', '--time', '30', container],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        state.update(stage='needs_attention', error_type='BoundedJobTimeout',
                     failed_job=job['job_name'],
                     elapsed_seconds=round(time.monotonic()-started, 2))
        save(state)
        return 'failed'
    elapsed = round(time.monotonic()-started, 2)
    if result.returncode:
        classes = re.findall(r'^([A-Za-z][A-Za-z0-9_]*(?:Error|Exception)):', result.stdout, re.M)
        state.update(stage='needs_attention', exit_code=result.returncode,
                     error_type=classes[-1] if classes else 'InferenceExitNonzero',
                     failed_job=job['job_name'], elapsed_seconds=elapsed)
        save(state)
        return 'failed'
    timing = re.findall(r'Running model inference with seed \d+ took ([0-9.]+) seconds', result.stdout)
    verified = check_output(job)
    state['completed'].append(job['job_name'])
    state['runs'].append({'job_name': job['job_name'], 'condition': job['condition'],
                          'group': job['group'], 'seed': job['seed'], 'samples': 5,
                          'wall_seconds': elapsed,
                          'model_inference_seconds': float(timing[-1]) if timing else None,
                          'verified': verified, 'completed_utc': stamp()})
    state.update(samples_completed=5*len(state['completed']),
                 jobs_completed=len(state['completed']))
    for key in ['error_type', 'exit_code', 'failed_job']:
        state.pop(key, None)
    save(state)
    return 'ok'


def main():
    global ROOT, MODEL_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path,
                        help='prepared run directory from prepare_linker_inputs.py')
    parser.add_argument('--model-dir', required=True, type=Path,
                        help='AlphaFold 3 model parameter directory')
    parser.add_argument('--pilot', action='store_true', help='run only the first job')
    parser.add_argument('--adopt-only', action='store_true',
                        help='verify and record finished outputs, then exit without inference')
    args = parser.parse_args()
    ROOT = args.run_dir
    MODEL_DIR = args.model_dir
    with (ROOT/'worker.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'status': 'already_running'}))
            return
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()

        actual = subprocess.check_output(['docker', 'image', 'inspect', IMAGE, '--format', '{{.Id}}'],
                                         text=True).strip()
        assert actual == EXPECTED_IMAGE, actual
        chem = hashlib.sha256((ROOT/'chemistry/linker-and-saccharides.cif').read_bytes()).hexdigest()
        assert chem == EXPECTED_CHEMISTRY, chem

        jobs = json.loads((ROOT/'jobs.json').read_text())
        jobs.sort(key=lambda j: (ORDER.index(j['condition']), j['seed'], j['group']))
        state = json.loads((ROOT/'state.json').read_text()) if (ROOT/'state.json').exists() else {
            'conditions': ORDER, 'stage': 'prepared', 'jobs_total': len(jobs),
            'samples_total': 5*len(jobs), 'completed': [], 'runs': []}

        # Never race an orphaned container from an earlier attempt.
        while our_containers():
            state.update(stage='waiting_for_orphan_container', orphans=our_containers())
            save(state)
            time.sleep(60)
        adopted = adopt_finished(jobs, state)
        if args.adopt_only:
            state.update(stage='pilot_passed' if state['completed'] else 'prepared',
                         current_job=None, current_container=None)
            save(state)
            print(json.dumps({'status': 'adopt_only', 'adopted': adopted,
                              'completed': len(state['completed'])}))
            return

        pending = [j for j in jobs if j['job_name'] not in state['completed']]
        if args.pilot:
            pending = pending[:1]
        for job in pending:
            if (ROOT/'PAUSE').exists():
                state.update(stage='paused_between_jobs')
                save(state)
                print(json.dumps({'status': 'paused', 'completed': len(state['completed'])}))
                return
            outcome = run_job(job, state)
            if outcome != 'ok':
                print(json.dumps({'status': outcome, 'completed': len(state['completed'])}))
                return
        done = len(state['completed'])
        state.update(stage='batch_inference_complete' if done == len(jobs) else 'pilot_passed',
                     current_job=None, current_container=None)
        save(state)
        print(json.dumps({'status': 'ok', 'completed': done, 'total': len(jobs)}))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if ROOT is not None and (ROOT/'state.json').exists():
            state = json.loads((ROOT/'state.json').read_text())
            state.update(stage='needs_attention', error_type=type(exc).__name__)
            save(state)
        raise
