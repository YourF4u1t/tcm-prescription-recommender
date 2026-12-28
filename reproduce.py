"""Generate five herb recommendations for each course record."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from source.committee import aggregate, normalize
from source.data import csv_bytes, issued_queries, load_data, load_name_vectors
from source.features import set_features
from source.ranking import build_base, load_aligned


def verify(directory, checksums):
    for filename, expected in checksums.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f'Missing input: {path}. See README.md for setup.')
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'File mismatch: {path}')


def generate(course, rebuild, train):
    checks = json.loads((ROOT / 'checksums.json').read_text(encoding='utf-8'))
    verify(ROOT, checks['files'])
    verify(course, checks['course'])
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    models = ROOT / 'models'
    features, training, test, herbs, symptoms = load_data(course / 'data')
    fit = issued_queries(features, training)
    query = issued_queries(features, test)
    names = load_name_vectors(course / 'features/symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    inputs = set_features(query.combos, names)
    base = load_aligned(models / 'base.npz', 'baseline', fit, query)
    if rebuild:
        rebuilt = build_base(models, fit, query, training, inputs, names, config)
        if not np.array_equal(base, rebuilt):
            raise ValueError('Rebuilt base differs from frozen scores')
        base = rebuilt

    arrays = None
    if train:
        labels = torch.zeros((len(fit.ids), len(herbs)), dtype=torch.float32)
        for row, uid in enumerate(fit.ids):
            labels[row, sorted(training[uid])] = 1
        arrays = (fit.inverse, set_features(fit.combos, names), labels)

    committee = config['committee']
    mean = aggregate(inputs, len(herbs), models / 'committee', committee, arrays)
    share = committee['share']
    scores = (1 - share) * normalize(base) + share * normalize(mean)
    payload = csv_bytes(query, scores)
    if sha256(payload).hexdigest() != checks['submission']:
        raise ValueError('Output checksum mismatch. Check the Python environment and numerical libraries.')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course-dir', type=Path, required=True, help='Directory containing data/ and features/')
    parser.add_argument('--output', type=Path, default=Path('submission.csv'))
    parser.add_argument('--rebuild-base', action='store_true', help='Recompute the base branch from upstream scores')
    parser.add_argument('--retrain-committee', action='store_true', help='Retrain the eight prescription models')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):
        payload = generate(args.course_dir.resolve(), args.rebuild_base, args.retrain_committee)
    with args.output.open('xb') as stream:
        stream.write(payload)
    print(args.output, sha256(payload).hexdigest())


if __name__ == '__main__':
    main()
