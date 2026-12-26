"""VISORA overnight orchestration. Install in ml/run_pipeline.py on macOS.
Run from repository root: caffeinate -i python -u ml/run_pipeline.py
Requires the existing downloader and extraction jobs. No held-out evaluation.
"""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / 'artifacts/metrics'
EMB = ROOT / 'artifacts/embeddings'
JOBS = ROOT / 'artifacts/models/checkpoints'
REV = '2bcb4953a4cd2081ace0c81c97081891551128a2'
N = 1803460
SHARDS = [f'train-{i:05d}-of-00039' for i in range(39)]
STEPS = ['dataset_eda', 'verify_embeddings', 'audit_duplicates',
         'create_clean_manifest', 'consolidate_embeddings', 'create_splits', 'validate_splits']
MODELS = ['logistic_regression','mlp','linear_svm']


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    for attempt in range(4):
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            if attempt == 3:
                raise
            time.sleep(1)


def report(name):
    d = read(MET / (name + '_final.json'))
    require(d.get('stage', 'final') == 'final', 'Unexpected stage: ' + name)
    return d


def log(msg):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), msg, flush=True)


def status(stage, **info):
    log(stage)
    dest = MET / 'overnight_status.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(stage=stage, updated=datetime.now().astimezone().isoformat(),
                                   **info), indent=2))
    os.replace(tmp, dest)


def ready():
    p = read(MET / 'download_progress.json')
    require(p['revision'] == REV and p['total_files'] == 39, 'Unexpected dataset revision or shard count')
    expected = {'data/'+s+'.parquet' for s in SHARDS}
    downloaded = set(p['completed'])
    require(downloaded <= expected, 'Unexpected download manifest')
    if p['failed_files'] and len(downloaded)+len(p['failed_files']) >= 39:
        raise RuntimeError('Failed downloads. Restart downloader, then extractor and runner.')
    summaries = [EMB/s/'summary.json' for s in SHARDS]
    done = sum(f.exists() for f in summaries)
    if downloaded != expected or done != 39:
        status(f'Waiting | downloaded {len(downloaded)}/39 | extracted {done}/39')
        return False
    total = 0
    model_revs = set()
    for s, path in zip(SHARDS, summaries):
        d = read(path)
        require(d['filename'] == 'data/'+s+'.parquet' and d['dataset_revision'] == REV
                and d['model'] == 'openai/clip-vit-base-patch32'
                and d['embedding_dimensions'] == 512, 'Unexpected source or encoder: '+s)
        model_revs.add(d['model_revision'])
        require(d['valid_images'] + d['invalid_images'] == d['total_rows']
                and d['valid_images'] > 0, 'Row mismatch: '+s)
        total += d['total_rows']
    require(total == N and len(model_revs) == 1, 'Inconsistent totals or model revisions')
    return True


def execute(args):
    command = [sys.executable, '-u', '-m', *args]
    status('Running ' + ' '.join(args))
    subprocess.run(command, cwd=ROOT, check=True)


def preprocess():
    require(shutil.disk_usage(ROOT).free >= 8 * 1024**3, 'Free at least 8 GiB for final outputs.')
    for i, step in enumerate(STEPS):
        args = ['ml.preprocessing.'+step]
        if i >= 4:
            args += ['--stage','final']
        execute(args)
        if step == 'dataset_eda':
            d = report('dataset_statistics')
            require(d['total_images'] == N and d['represented_classes'] == 365, 'EDA mismatch')
        if step == 'verify_embeddings':
            q = report('embedding_quality')
            require(q['completed_shards'] == 39 and q['represented_classes'] == 365 and
                    all(q[k] == 0 for k in ('nan_values','infinite_values','invalid_labels',
                                             'invalid_hashes','invalid_normalizations')),
                    'Embedding quality check failed. Inspect embedding_quality_final.json')
        if step == 'create_clean_manifest':
            a, c = report('duplicate_audit'), report('cleaning_report')
            require(c['completed_shards'] == 39 and c['remaining_classes'] == 365 and
                    c['source_rows'] == N and c['valid_embeddings'] == q['total_embeddings'] == a['total_images']
                    and c['clean_samples'] == a['estimated_clean_samples']
                    and c['clean_samples'] + c['redundant_duplicates_removed'] +
                    c['conflicting_samples_quarantined'] + c['invalid_source_rows'] == N,
                    'Audit and cleaning counts disagree')
    v = report('independent_validation')
    require(v['validation_passed'] and v['failed_checks'] == 0 and
            not v['exact_duplicate_leakage'] and v['total_classes'] == 365 and
            v['total_samples'] == c['clean_samples'], 'Final split validation failed')


def preflight():
    require(not sys.flags.optimize, 'Run Python without -O')
    for f in ['ml/preprocessing/'+s+'.py' for s in STEPS] + [
        'ml/training/'+s+'.py' for s in ('training_config','models','train_engine')]:
        path = ROOT/f
        compile(path.read_bytes(), str(path), 'exec')
    require(len(read(MET/'class_names.json')) == 365, 'Class mapping is incomplete')
    require((MET/'download_progress.json').exists(), 'Start the downloader first')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Readiness check only')
    args = parser.parse_args()
    preflight()
    with (MET/'overnight.lock.tmp').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A runner is already active. Leave it running.')
        try:
            if args.check:
                log('Preflight passed. Ready for preprocessing: '+str(ready()))
                return
            while not ready():
                time.sleep(60)
            preprocess()
            scores = {}
            identity = None
            for model in MODELS:
                execute(['ml.training.train_engine','--final','--model',model,'--run','visora_v1'])
                folder = JOBS/'visora_v1'/model
                h = read(folder/'history.json')
                require(h['done'] and not h['identity']['smoke'] and
                        h['identity']['name'] == model and (folder/'best.pt').is_file(),
                        'Incomplete model: '+model)
                if identity is None:
                    identity = h['identity']['dataset']
                require(identity == h['identity']['dataset'], 'Training datasets differ')
                best = next(e for e in h['history'] if e['epoch'] == h['best_epoch'])
                scores[model] = dict(epoch=h['best_epoch'], **best['validation'])
                status('Finished '+model, validation=scores)
            winner = max(scores, key=lambda m: scores[m]['macro_f1'])
            status('Complete. Final test evaluation pending.', selected=winner, validation=scores)
            log('Best validation macro F1: '+winner)
        except (Exception, KeyboardInterrupt) as e:
            status('Stopped', error=repr(e))
            raise


if __name__ == '__main__':
    main()
