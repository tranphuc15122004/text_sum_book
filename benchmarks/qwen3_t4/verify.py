"""Verify completeness, context limits and provenance before reporting scores."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil

from run import CONTEXT, DATA, METHODS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--pilot', action='store_true')
    variants.add_argument('--merge-probe', action='store_true')
    args = parser.parse_args()
    config = json.loads((args.run_dir/'run_config.json').read_text())
    manifest_path = DATA/'manifest.json'
    assert config['dataset_sha256'] == sha256(manifest_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    cases = {x['id']:x for x in manifest['cases']}
    guards = {x['id']:x for x in manifest['negative_cases']}
    if args.pilot:
        expected = {('technical-counter', 'pyramid-schema')}
    elif args.merge_probe:
        expected = {('fiction-beacon','pyramid-merge')}
    else:
        expected = {(case, method) for case in cases for method in METHODS}
        expected.update((case,'guard') for case in guards)
        expected.add(('fiction-door', 'auto'))
    results = json.loads((args.run_dir/'results.json').read_text())
    received = {(row['case_id'],row['method']) for row in results}
    assert expected == received and len(received) == len(results), (expected - received,received - expected)
    counts = Counter()
    exported = {}
    for row in results:
        directory = args.run_dir/'cases'/f"{row['case_id']}-{row['method']}"
        log_path = directory/'calls.jsonl'
        log = [json.loads(line) for line in log_path.read_text().splitlines()] if log_path.exists() else []
        assert len(log) == row['requests']
        for request in log:
            usage = request['usage']
            if request['http_status'] == 200:
                assert usage['prompt_tokens'] + request['max_output_tokens'] <= CONTEXT
                assert usage['completion_tokens'] <= request['max_output_tokens']
                counts['model_requests'] += 1
                counts['input_tokens'] += usage['prompt_tokens']
                counts['output_tokens'] += usage['completion_tokens']
                counts['truncated_requests'] += request['finish_reason'] == 'length'
            else:
                counts['http_errors'] += 1
        if row.get('method') in {'pyramid','pyramid-schema','pyramid-merge','auto'} and row['published']:
            final = Path(row['final_path'])
            assert row['ledger']['current_seam'] == 'FINISH_COMPLETE'
            assert sha256(final.read_bytes()).hexdigest() == row['ledger']['final_summary_sha256']
            counts['pipeline_finals_verified'] += 1
        if row['method']=='guard':
            expected_code = guards[row['case_id']]['expected']
            if expected_code is not None:
                assert row['status_code']==expected_code and not row['published']
                counts['expected_guard_responses'] += 1
            else:
                counts['bare_length_failed_process'] += row.get('finish_state')=='process_failed'
        if row.get('artifact'):
            origin = args.run_dir/row['artifact']
            assert origin.is_file() and origin.stat().st_size
            target = args.output_dir/'outputs'/row['method']/(row['case_id']+'.'+origin.name)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(origin,target)
            exported[f"{row['method']}/{row['case_id']}"] = str(target.relative_to(args.output_dir))
            counts['artifacts_exported'] += 1
    report = dict(dataset_sha256=config['dataset_sha256'], pairs=len(results), runtime=config['runtime'],
                  verification=dict(counts), artifacts=exported)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    name = 'pilot_verification.json' if args.pilot else 'merge_verification.json' if args.merge_probe else 'verification.json'
    (args.output_dir/name).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(name,len(results),dict(counts))


if __name__ == '__main__':
    main()
