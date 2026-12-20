#!/usr/bin/env python3
"""Combine completed externally served checkpoint runs for offline judging."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks' / 'safe_baselines'))
from validate_run import validate_results

MODELS = ('summ-8b', 'summ-4b', 'summ-1.7b', 'summ-0.6b')
QUALITY_MODES = 'sequential,intro,aspect_auto,aspect_custom,query'
PERF_MODES = 'intro,sequential,aspect_auto,query'


def merge(out: Path) -> None:
    config = json.loads((out / 'arena_config.json').read_text(encoding='utf-8'))
    manifest = out / ('smoke_subset/smoke_subset.json' if config['profile'] == 'smoke' else 'manifest_base.json')
    perf_manifest = out / 'perf_subset/perf_subset.json'
    records = []
    traces = out / 'artifacts' / 'traces'
    traces.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        model_dir = out / 'checkpoints' / model
        if not (model_dir / '.done').is_file():
            raise ValueError(f'Checkpoint has not completed: {model}')
        quality = model_dir / 'quality'
        validate_results(quality, manifest, [f'booksum_v3:{model}'], QUALITY_MODES.split(','), exact=True)
        for round_no in range(1, 2 if config['profile'] == 'smoke' else 3):
            for concurrency in (1, 8):
                perf = out / 'perf' / model / f'c{concurrency}_r{round_no}'
                if not (perf / '.done').is_file():
                    raise ValueError(f'Incomplete performance block: {perf}')
                validate_results(perf, perf_manifest, [f'booksum_v3:{model}'], PERF_MODES.split(','), exact=True)
        records.extend(line for line in (quality / 'results.jsonl').read_text(encoding='utf-8').splitlines() if line.strip())
        shutil.copytree(quality / 'artifacts' / 'traces', traces, dirs_exist_ok=True)
    (out / 'results.jsonl').write_text('\n'.join(records) + '\n', encoding='utf-8')
    shutil.copy2(manifest, out / 'manifest.json')
    shutil.copy2(out / 'base_run_meta.json', out / 'run_meta.json')
    metadata = {'models': list(MODELS), 'measurement': 'warm served endpoints',
                'cache_state': 'not controlled', 'serving_config': 'externally managed',
                'profile': config['profile']}
    (out / 'arena_meta.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    merge(parser.parse_args().out_dir.resolve())


if __name__ == '__main__':
    main()
