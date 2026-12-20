"""Build a portable snapshot for reproducing the per-batch SMPL timing test."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'artifacts' / 'smpl_retest_20261217.zip'
files = set()
for pattern in ('*.py', '*.txt', '*.md', 'LICENSE', 'configs/**/*'):
    files.update(p for p in ROOT.glob(pattern) if p.is_file())
source = ROOT / 'data/stereo_capture/pose_batches'
files.add(source / 'manifest.jsonl')
for line in (source / 'manifest.jsonl').read_text(encoding='utf-8').splitlines():
    if line.strip():
        name = json.loads(line)['file']
        if Path(name).name != name or not name.endswith('.npz'):
            raise ValueError(name)
        files.add(source / name)
for name in ('bone_lengths.npy', 'projections.npy'):
    if (source / name).is_file():
        files.add(source / name)
for name in ('run_config.json', 'events.jsonl', 'capture_log.csv'):
    files.add(ROOT / 'data/stereo_capture' / name)
files.update(p for p in (ROOT / 'test/smpl_per_batch_timing_retest').rglob('*')
             if p.is_file())
hybrik = ROOT / 'third_party/HybrIK'
files.update(p for p in (hybrik / 'hybrik').rglob('*.py'))
for pattern in ('LICENSE*', 'README*'):
    files.update(p for p in hybrik.glob(pattern) if p.is_file())
for name in ('basicModel_neutral_lbs_10_207_0_v1.0.0.pkl', 'J_regressor_h36m.npy'):
    files.add(hybrik / 'model_files' / name)
attachment = Path(r'C:/Users/liuti/.codex/attachments/ae941360-925e-4c98-b661-805ffadf85f3/Pasted text.txt')
command = ('python -u smpl_pipeline.py --pose3d-dir data/stereo_capture/pose_batches '
           '--per-batch --input-scale 0.01 --device cuda:0 --iterations 50 '
           '--learning-rate 0.02 --spine-prior-weight 0.02 '
           '--spine-cancel-tolerance-deg 15 --spine-bend-limit-deg 45 '
           '--output-dir test/smpl_per_batch_timing_new_machine --skip-video')
readme = '''SMPL per-batch timing reproduction

Run all commands from the extracted directory.
Create or activate a Python environment with numpy and a CUDA-enabled torch.
The recorded source environment uses Python 3.8.20, numpy 1.24.4 and torch 2.4.1+cu121.
Select a torch build compatible with the target GPU and driver.
Matplotlib and opencv-python are needed only if you enable preview video.

Run the same input batches with 50 iterations and spine prior weight 0.02.
The first effective batch includes first-use overhead. Compare later batches.
The model is loaded once. IK and optimization timings synchronize CUDA and
exclude model loading, input/output file writes and video rendering.
Zero-valid-frame batches are skipped.

COMMAND
''' + command + '''

The original results are in test/smpl_per_batch_timing_retest.
New results use a separate output directory to preserve the baseline.
The pasted original terminal log is in records/original_terminal_log.txt.
Source GPU and package information is in records/source_environment.txt.
SHA256SUMS.json lists the SHA256 hash of every payload file.

Included assets contain the local neutral SMPL model for this test.
Use the model under its existing license terms.
Raw camera videos, YOLO weights, SMPL-X models and Git history are excluded.
This bundle is intended for offline SMPL timing reproduction.
'''
environment = []
for cmd in ([sys.executable, '-m', 'pip', 'freeze'],
            ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv'],
            ['git', 'rev-parse', 'HEAD']):
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
    environment.append('COMMAND ' + ' '.join(cmd) + '\n' + result.stdout + result.stderr)
payload = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(files)}
payload['README_RETEST.txt'] = readme.encode('utf-8')
payload['run_retest.ps1'] = (command + '\n').encode('utf-8')
payload['run_retest.sh'] = ('#!/usr/bin/env bash\nset -e\n' + command + '\n').encode('utf-8')
payload['records/original_terminal_log.txt'] = attachment.read_bytes()
payload['records/source_environment.txt'] = '\n'.join(environment).encode('utf-8')
hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(OUTPUT, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for name, data in payload.items():
        archive.writestr(name, data)
    archive.writestr('SHA256SUMS.json', json.dumps(hashes, indent=2))
with zipfile.ZipFile(OUTPUT) as archive:
    assert archive.testzip() is None
    for name, digest in hashes.items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
print(f'Created {OUTPUT}\nFiles: {len(payload) + 1}\nBytes: {OUTPUT.stat().st_size}')
