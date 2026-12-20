from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1] / 'benchmarks' / 'safe_baselines'
sys.path.insert(0, str(HARNESS))
import luna_judge
import run_eval
import validate_run
from metrics import make_sample_uid


def test_result_validation_detects_missing_and_failed_samples(tmp_path: Path) -> None:
    book = tmp_path / 'book.txt'
    book.write_text('Nội dung cuốn sách', encoding='utf-8')
    profile = tmp_path / 'profile.json'
    profile.write_text('{}', encoding='utf-8')
    entry = {'profile_path': str(profile), 'book_path': str(book), 'roles': ['mode2_sequential'],
             'split': 'SAFE', 'book_id': 'book', 'book_name': 'book', 'book_sha256': 'abc',
             'bucket': '<4K', 'in_words': 4, 'est_tokens': 8}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'books': [entry]}), encoding='utf-8')
    out = tmp_path / 'run'
    traces = out / 'artifacts' / 'traces'
    traces.mkdir(parents=True)
    uid = make_sample_uid('booksum_v3:summ-8b', 'SAFE', 'sequential', 'book')
    record = {'sample_uid': uid, 'system': 'booksum_v3:summ-8b', 'status': 'ok'}
    (traces / f'{uid}.json').write_text('{"clean_summary":"Tóm tắt"}')
    results = out / 'results.jsonl'
    results.write_text(json.dumps(record) + '\n')
    validate_run.validate_results(out, manifest, ['booksum_v3:summ-8b'], ['sequential'])
    (traces / f'{uid}.json').write_text('{"clean_summary":"  "}')
    with pytest.raises(ValueError, match='Empty successful sample'):
        validate_run.validate_results(out, manifest, ['booksum_v3:summ-8b'], ['sequential'])
    (traces / f'{uid}.json').write_text('{"clean_summary":"Tóm tắt"}')
    results.write_text(json.dumps(record) + '\n' + json.dumps({'sample_uid': 'unexpected'}) + '\n')
    with pytest.raises(ValueError, match='Unexpected 1 samples'):
        validate_run.validate_results(out, manifest, ['booksum_v3:summ-8b'], ['sequential'], exact=True)
    results.write_text('')
    with pytest.raises(ValueError, match='Missing 1 expected'):
        validate_run.validate_results(out, manifest, ['booksum_v3:summ-8b'], ['sequential'])
    record.update(status='error', error_type='timeout')
    results.write_text(json.dumps(record) + '\n')
    with pytest.raises(ValueError, match='Sample failed'):
        validate_run.validate_results(out, manifest, ['booksum_v3:summ-8b'], ['sequential'])


def test_resume_discards_only_partial_tail(tmp_path: Path) -> None:
    path = tmp_path / 'results.jsonl'
    path.write_bytes(b'{"sample_uid":"good","status":"ok"}\n{"sample_uid":"part')
    records, done = run_eval._load_existing_records(path)
    assert list(records) == ['good']
    assert done == {'good'}
    assert path.read_bytes() == b'{"sample_uid":"good","status":"ok"}\n'


def test_resume_retains_known_context_failures_but_retries_server_errors(tmp_path: Path) -> None:
    path = tmp_path / 'results.jsonl'
    records = [
        {'sample_uid': 'context', 'system': 'anhha_think:summ-8b', 'status': 'error', 'error_type': 'context_overflow'},
        {'sample_uid': 'timeout', 'system': 'anhha_think:summ-8b', 'status': 'error', 'error_type': 'timeout'},
        {'sample_uid': 'other_context', 'system': 'booksum_v3:summ-8b', 'status': 'error', 'error_type': 'context_overflow'},
    ]
    path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    _, done = run_eval._load_existing_records(path)
    assert done == {'context'}


def test_empty_summary_is_recorded_as_retryable_failure(tmp_path: Path) -> None:
    task = {'split': 'SAFE', 'mode': 'intro', 'book_id': 'book', 'book_name': 'book',
            'book_sha256': 'abc', 'probe_id': '', 'request_text': ''}
    record = {'sample_uid': 'empty', 'status': 'ok', 'non_empty': False}
    run_eval._save_trace_and_summary(tmp_path, 'summ_infer:summ-8b', task, '  ', '', record, [])
    assert record['status'] == 'error'
    assert record['error_type'] == 'empty_output'
    trace = json.loads((tmp_path / 'artifacts/traces/empty.json').read_text())
    assert trace['status'] == 'error'
    path = tmp_path / 'results.jsonl'
    path.write_text(json.dumps(record) + '\n')
    _, done = run_eval._load_existing_records(path)
    assert 'empty' not in done


def test_resume_retries_missing_trace_and_missing_dependency(tmp_path: Path) -> None:
    path = tmp_path / 'results.jsonl'
    records = [
        {'sample_uid': 'missing_trace', 'status': 'ok', 'non_empty': True},
        {'sample_uid': 'missing_dependency', 'status': 'skipped', 'error_type': 'missing_deps'},
    ]
    path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    _, done = run_eval._load_existing_records(path)
    assert done == set()


def test_judge_resumes_partial_multicandidate_task(tmp_path: Path) -> None:
    bundle = tmp_path / 'judge_bundle'
    bundle.mkdir()
    task = {'task_id': 'one', 'task_type': 'multi_cand_quality', 'split': 'SAFE',
            'mode': 'sequential', 'book_id': 'book', 'candidates': [
                {'label': 'A', 'sample_uid': 'a', 'system': 'a'},
                {'label': 'B', 'sample_uid': 'b', 'system': 'b'}]}
    (bundle / 'judge_tasks.jsonl').write_text(json.dumps(task) + '\n')
    (bundle / 'books_evidence.jsonl').write_text(json.dumps({'book_id': 'book'}) + '\n')
    (tmp_path / 'luna_scores.jsonl').write_text(json.dumps({'task_id': 'one', 'sample_uid': 'a'}) + '\n')
    luna_judge.run_luna_judge(tmp_path, '', '', 'mock', 1, 1, True, True)
    rows = validate_run.rows(tmp_path / 'luna_scores.jsonl')
    assert {row['sample_uid'] for row in rows} == {'a', 'b'}
    assert len(rows) == 2
    validate_run.validate_judge(tmp_path)


def test_arena_uses_existing_endpoint_and_completes_smoke(tmp_path: Path) -> None:
    import http.server
    import os
    import subprocess
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"summ-8b"}]}')

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"hello"}}]}')

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = tmp_path / 'base'
        books_dir = base / 'artifacts' / 'books'
        books_dir.mkdir(parents=True)
        entries = []
        for i in range(12):
            source = base / f'book{i}.txt'
            source.write_text('Một cuốn sách tiếng Việt.', encoding='utf-8')
            profile = books_dir / f'book{i}.json'
            profile.write_text('{}')
            entries.append({'profile_path': str(profile), 'book_path': str(source),
                'book_id': f'book{i}', 'book_name': f'book{i}',
                'book_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'roles': ['mode1_intro', 'mode2_sequential', 'mode3_aspect', 'mode4_query'],
                'split': 'CONSTROVERSIAL' if i < 2 else 'SAFE',
                'bucket': ['<4K', '4K-16K', '16K-32K', '32K-128K', '>128K'][i % 5],
                'in_words': 5, 'est_tokens': i + 5, 'custom_aspects': ['A'],
                'queries': [{'id': 'q1', 'question': 'Nội dung chính?', 'answerable': True}]})
        (base / 'manifest.json').write_text(json.dumps({'books': entries, 'total_books': len(entries)}))
        (base / 'run_meta.json').write_text(json.dumps({'args': {'enable_thinking': True}}))
        bin_dir = tmp_path / 'bin'
        bin_dir.mkdir()
        python_wrapper = bin_dir / 'python3'
        python_wrapper.write_text(f'''#!{sys.executable}
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if len(args) >= 2 and args[0] == '-B' and args[1].endswith('/run_eval.py'):
    sys.path.insert(0, {str(HARNESS)!r})
    from run_eval import _build_tasks
    from metrics import make_sample_uid
    def value(flag): return args[args.index(flag) + 1]
    manifest = json.loads(Path(value('--manifest')).read_text())
    tasks = _build_tasks(manifest, value('--modes').split(','), '')
    out = Path(value('--out-dir')); traces = out / 'artifacts' / 'traces'; traces.mkdir(parents=True, exist_ok=True)
    system = 'booksum_v3:' + value('--summ-infer-model')
    records = []
    for task in tasks:
        uid = make_sample_uid(system, task['split'], task['mode'], task['book_id'], task['probe_id'])
        record = {{'sample_uid': uid, 'system': system, 'status': 'ok', 'mode': task['mode']}}
        records.append(record); (traces / (uid + '.json')).write_text('{{"clean_summary":"Tóm tắt"}}')
    marker = os.environ.get('INJECT_PERF_FAILURE')
    if out.name == 'c1_r1' and marker and (marker == 'always' or not Path(marker).exists()):
        records = records[:-1]
        if marker != 'always': Path(marker).touch()
    (out / 'results.jsonl').write_text(''.join(json.dumps(row) + '\\n' for row in records))
    sys.exit(0)
os.execv({sys.executable!r}, [{sys.executable!r}] + args)
''')
        python_wrapper.chmod(0o755)
        smi = bin_dir / 'nvidia-smi'
        smi.write_text('#!/bin/sh\ncase " $* " in *" -l "*) printf "timestamp,memory.used\\nnow,1\\n"; exec sleep 60;; *) echo "mock GPU, driver, memory";; esac\n')
        smi.chmod(0o755)
        env = {**os.environ, 'PATH': str(bin_dir) + os.pathsep + os.environ['PATH'],
               'BASE_8B_DIR': str(base), 'OUT_DIR': str(tmp_path / 'arena'),
               'MODEL_SERVER': f'http://127.0.0.1:{server.server_port}', 'MODEL_ID': 'summ-8b',
               'INJECT_PERF_FAILURE': str(tmp_path / 'perf-failure-injected')}
        repo = HARNESS.parents[1]
        command = ['bash', str(repo / 'benchmarks/ckpt_arena/run_ckpt_arena.sh'), '--profile', 'smoke']
        wrong_model_env = {**env, 'MODEL_ID': 'summ-4b'}
        wrong_model = subprocess.run(command, cwd=repo, env=wrong_model_env, capture_output=True, text=True, timeout=60)
        assert wrong_model.returncode != 0
        assert 'Expected model' in wrong_model.stderr
        assert not (tmp_path / 'arena/checkpoints/summ-4b/.done').exists()
        first = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=60)
        assert first.returncode == 0, first.stdout + first.stderr
        assert (tmp_path / 'arena/checkpoints/summ-8b/.done').exists()
        for c in (1, 8):
            assert (tmp_path / f'arena/perf/summ-8b/c{c}_r1/.done').exists()
        assert len(list((tmp_path / 'arena/perf/summ-8b').glob('c1_r1.interrupted.*'))) == 1
        second = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=60)
        assert second.returncode == 0, second.stdout + second.stderr
        assert 'You may switch' in second.stdout
        failing_env = {**env, 'OUT_DIR': str(tmp_path / 'failed-arena'), 'INJECT_PERF_FAILURE': 'always'}
        failed = subprocess.run(command, cwd=repo, env=failing_env, capture_output=True, text=True, timeout=60)
        assert failed.returncode != 0
        assert 'Performance block failed' in failed.stderr
        assert not (tmp_path / 'failed-arena/checkpoints/summ-8b/.done').exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_real_eval_cli_all_systems_with_mock_endpoints(tmp_path: Path) -> None:
    """Exercise actual eval CLI and traces with all six systems via mock HTTP."""
    import http.server
    import os
    import subprocess
    import threading
    from test_v3_api_service import _mock_transport
    from metrics import build_book_profile

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send_json(self, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/v1/models':
                self.send_json({'data': [{'id': 'summ-8b'}]})
            else:
                self.send_json({'status': 'ok', 'model': 'mock-decider'})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path.endswith('/chat/completions'):
                self.send_json(_mock_transport(payload, self.path))
            else:
                self.send_json({'answers': {'faithful_sent': {'type': 'noul', 'noul': 0.96, 'confidence': 0.95}}})

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f'http://127.0.0.1:{server.server_port}'
        out = tmp_path / 'run'
        books = out / 'artifacts' / 'books'
        books.mkdir(parents=True)
        entries = []
        for name, split in [('safe', 'SAFE'), ('controversial', 'CONSTROVERSIAL')]:
            path = tmp_path / f'{name}.txt'
            content = ('Chương 1: Nguyên tắc quản lý và bài học thực hành.\n' * 20).strip()
            path.write_text(content, encoding='utf-8')
            profile = build_book_profile(content, path.name, split=split, book_path=str(path))
            profile_path = books / f'{name}.json'
            profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding='utf-8')
            entry = dict(profile)
            entry['profile_path'] = str(profile_path)
            entry['roles'] = ['mode1_intro', 'mode2_sequential', 'mode3_aspect', 'mode4_query']
            entry['custom_aspects'] = ['Nguyên tắc', 'Thực hành']
            entry['queries'] = [{'id': 'q1', 'question': 'Nguyên tắc chính là gì?', 'answerable': True}]
            entries.append(entry)
        manifest = tmp_path / 'manifest.json'
        manifest.write_text(json.dumps({'books': entries, 'total_books': 2,
                                        'split_counts': {'SAFE': 1, 'CONSTROVERSIAL': 1}}, ensure_ascii=False))
        systems = 'booksum_v3,summ_infer,summ_infer_decider,anhha_think,anhha_acc,truncate_ss'
        modes = 'sequential,intro,aspect_auto,aspect_custom,query'
        command = [sys.executable, '-B', str(HARNESS / 'run_eval.py'), '--manifest', str(manifest),
                   '--out-dir', str(out), '--systems', systems, '--modes', modes,
                   '--summ-infer-server', url, '--summ-infer-model', 'summ-8b',
                   '--anhha-server', url, '--anhha-model', 'summ-8b', '--decider-url', url,
                   '--max-tokens', '128', '--v3-max-concurrency', '1', '--timeout', '10', '--resume']
        env = {**os.environ, 'PYTHONPATH': str(HARNESS.parents[1]) + os.pathsep + os.environ.get('PYTHONPATH', '')}
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        names = [f'{system}:summ-8b' for system in systems.split(',')]
        validate_run.validate_results(out, manifest, names, modes.split(','))
        before = (out / 'results.jsonl').read_text()
        retry = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
        assert retry.returncode == 0, retry.stdout + retry.stderr
        assert (out / 'results.jsonl').read_text() == before

        # Exercise the real transformers embedding backend using tiny local weights.
        from transformers import BertConfig, BertModel, BertTokenizer
        model_dir = tmp_path / 'tiny-embedding-model'
        model_dir.mkdir()
        vocab = model_dir / 'vocab.txt'
        vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nnoi\ndung\nchinh\n', encoding='utf-8')
        BertTokenizer(vocab_file=str(vocab)).save_pretrained(model_dir)
        BertModel(BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=32)).save_pretrained(model_dir)
        server_env = {**env, 'OUT_DIR': str(out), 'BGE_M3_PATH': str(model_dir), 'BGE_PYTHON': sys.executable,
                      'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
        runner = str(HARNESS / 'run_b200_suite.sh')
        score = subprocess.run(['bash', runner, '--phase', 'score'], env=server_env, capture_output=True,
                               text=True, timeout=120)
        assert score.returncode == 0, score.stdout + score.stderr
        validate_run.validate_bge(out)
        validate_run.validate_bundle(out)
        snapshot = subprocess.run(['bash', runner, '--phase', 'snapshot'], env=server_env, capture_output=True,
                                  text=True, timeout=120)
        assert snapshot.returncode == 0, snapshot.stdout + snapshot.stderr
        archive = tmp_path / 'run_snapshot.tar.gz'
        checksum = tmp_path / 'run_snapshot.tar.gz.sha256'
        subprocess.run(['sha256sum', '-c', checksum.name], cwd=tmp_path, check=True, capture_output=True)

        # Simulate another machine with no original server paths.
        import shutil
        import tarfile
        shutil.move(out, tmp_path / 'server-output-hidden')
        for entry in entries:
            Path(entry['book_path']).unlink()
        local = tmp_path / 'local'
        local.mkdir()
        with tarfile.open(archive) as bundle:
            bundle.extractall(local, filter='data')
        local_out = local / 'run'
        local_env = {**env, 'OUT_DIR': str(local_out), 'KIND': 'production', 'LUNA_MOCK': '1',
                     'MPLCONFIGDIR': str(tmp_path / 'matplotlib')}
        judge = subprocess.run(['bash', str(HARNESS / 'judge_local.sh')], env=local_env,
                               capture_output=True, text=True, timeout=120)
        assert judge.returncode == 0, judge.stdout + judge.stderr
        validate_run.validate_judge(local_out)
        assert (local_out / 'human_audit_sheet.csv').is_file()
        assert len(list((local_out / 'plots').glob('*.png'))) == 10
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_arena_four_checkpoints_real_inference_and_portable_bundle(tmp_path: Path) -> None:
    """Run all four Arena checkpoint rounds over mock HTTP using real pipeline code."""
    import http.server
    import os
    import subprocess
    import threading
    from test_v3_api_service import _mock_transport
    from metrics import build_book_profile
    from transformers import BertConfig, BertModel, BertTokenizer

    active_model = {'name': 'summ-8b'}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.respond({'data': [{'id': active_model['name']}]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.respond(_mock_transport(payload, self.path))

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = tmp_path / 'base'
        books_dir = base / 'artifacts' / 'books'
        books_dir.mkdir(parents=True)
        entries = []
        for i in range(12):
            source = tmp_path / f'book{i}.txt'
            content = (f'Chương 1: Nguyên tắc quản lý của sách {i}.\n' * 6).strip()
            source.write_text(content, encoding='utf-8')
            profile = build_book_profile(content, source.name, split='CONSTROVERSIAL' if i < 2 else 'SAFE', book_path=str(source))
            profile['bucket'] = ['<4K', '4K-16K', '16K-32K', '32K-128K', '>128K'][i % 5]
            profile_path = books_dir / f'book{i}.json'
            profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding='utf-8')
            entry = dict(profile)
            entry.update(profile_path=str(profile_path), roles=['mode1_intro', 'mode2_sequential', 'mode3_aspect', 'mode4_query'],
                         custom_aspects=['Nguyên tắc'], queries=[{'id': 'q1', 'question': 'Nguyên tắc nào?', 'answerable': True}])
            entries.append(entry)
        (base / 'manifest.json').write_text(json.dumps({'books': entries, 'total_books': len(entries),
                                                        'split_counts': {'SAFE': 10, 'CONSTROVERSIAL': 2}}, ensure_ascii=False))
        (base / 'run_meta.json').write_text(json.dumps({'args': {'enable_thinking': False, 'max_tokens': 128, 'timeout': 10}}))
        model_dir = tmp_path / 'tiny-model'
        model_dir.mkdir()
        vocab = model_dir / 'vocab.txt'
        vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nnoi\ndung\nchinh\n', encoding='utf-8')
        BertTokenizer(vocab_file=str(vocab)).save_pretrained(model_dir)
        BertModel(BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=32)).save_pretrained(model_dir)
        bin_dir = tmp_path / 'bin'
        bin_dir.mkdir()
        smi = bin_dir / 'nvidia-smi'
        smi.write_text('#!/bin/sh\ncase " $* " in *" -l "*) printf "timestamp,memory.used\\nnow,1\\n"; exec sleep 60;; *) echo "mock GPU, driver, memory";; esac\n')
        smi.chmod(0o755)
        out = tmp_path / 'arena'
        env = {**os.environ, 'PATH': str(bin_dir) + os.pathsep + os.environ['PATH'],
               'BASE_8B_DIR': str(base), 'OUT_DIR': str(out), 'BGE_M3_PATH': str(model_dir),
               'BGE_PYTHON': sys.executable, 'MODEL_SERVER': f'http://127.0.0.1:{server.server_port}',
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
               'PYTHONPATH': str(HARNESS.parents[1]) + os.pathsep + os.environ.get('PYTHONPATH', ''),
               'MPLCONFIGDIR': str(tmp_path / 'mpl')}
        runner = str(HARNESS.parents[1] / 'benchmarks/ckpt_arena/run_ckpt_arena.sh')
        for model in ('summ-8b', 'summ-4b', 'summ-1.7b', 'summ-0.6b'):
            active_model['name'] = model
            result = subprocess.run(['bash', runner, '--phase', 'run', '--profile', 'smoke'],
                                    env={**env, 'MODEL_ID': model}, capture_output=True, text=True, timeout=120)
            assert result.returncode == 0, result.stdout + result.stderr
        score = subprocess.run(['bash', runner, '--phase', 'score'], env=env, capture_output=True, text=True, timeout=120)
        assert score.returncode == 0, score.stdout + score.stderr
        validate_run.validate_bge(out)
        validate_run.validate_bundle(out)
        snap = subprocess.run(['bash', runner, '--phase', 'snapshot'], env=env, capture_output=True, text=True, timeout=120)
        assert snap.returncode == 0, snap.stdout + snap.stderr
        subprocess.run(['sha256sum', '-c', 'arena_snapshot.tar.gz.sha256'], cwd=tmp_path, check=True, capture_output=True)
        import shutil
        import tarfile
        shutil.move(out, tmp_path / 'arena-hidden')
        shutil.move(base, tmp_path / 'base-hidden')
        for entry in entries:
            Path(entry['book_path']).unlink()
        local = tmp_path / 'local'
        local.mkdir()
        with tarfile.open(tmp_path / 'arena_snapshot.tar.gz') as archive:
            archive.extractall(local, filter='data')
        local_out = local / 'arena'
        judge = subprocess.run(['bash', str(HARNESS / 'judge_local.sh')],
                               env={**env, 'OUT_DIR': str(local_out), 'KIND': 'arena', 'LUNA_MOCK': '1'},
                               capture_output=True, text=True, timeout=120)
        assert judge.returncode == 0, judge.stdout + judge.stderr
        validate_run.validate_judge(local_out)
        validate_run.validate_judge(local_out / 'judge_rep')
        stats = json.loads((local_out / 'arena_report' / 'arena_stats.json').read_text())
        assert len(stats['models']) == 4
        assert stats['latency']['source'] == 'perf'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_production_full_runner_with_real_api_and_mock_models(tmp_path: Path) -> None:
    """Exercise Production smoke orchestration, real API, scoring and packaging."""
    import http.server
    import os
    import subprocess
    import threading
    from test_v3_api_service import _build_minimal_pdf, _mock_transport
    from src.api.http_server import create_stdlib_http_server
    from src.api.worker import BookSumAPIService
    from src.core.config import BookSumV3Config
    from src.core.vllm_adapter import DualProtocolVLLMClient
    from transformers import BertConfig, BertModel, BertTokenizer

    class Models(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/v1/models':
                self.respond({'data': [{'id': 'summ-8b'}]})
            else:
                self.respond({'status': 'ok', 'model': 'mock-decider'})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path.endswith('/chat/completions'):
                self.respond(_mock_transport(payload, self.path))
            else:
                self.respond({'answers': {'faithful_sent': {'type': 'noul', 'noul': 0.96, 'confidence': 0.95}}})

    class FakeOCR:
        def extract_markdown(self, path: Path) -> list[str]:
            return ['Chương 1: Nội dung sách được nhận dạng từ trang quét.'] * 2

    model_server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Models)
    model_thread = threading.Thread(target=model_server.serve_forever, daemon=True)
    model_thread.start()
    cfg = BookSumV3Config(max_concurrency=4, index_cache_dir=tmp_path / 'api-index', verify_conclusion=False)
    service = BookSumAPIService(cfg, db_path=tmp_path / 'api.db', storage_dir=tmp_path / 'uploads',
                                client=DualProtocolVLLMClient(cfg, transport=_mock_transport), ocr_adapter=FakeOCR())
    api_server, api_url = create_stdlib_http_server(service)
    try:
        safe, controversial = tmp_path / 'safe', tmp_path / 'controversial'
        safe.mkdir()
        controversial.mkdir()
        # Distinct vocabulary avoids the manifest's duplicate and near-duplicate filtering.
        for directory, count in ((safe, 6), (controversial, 2)):
            for i in range(count):
                words = ' '.join(f'{directory.name}{i}mot{j}' for j in range(180))
                (directory / f'{directory.name}_{i}.txt').write_text('Chương 1: Quản lý\n' + words, encoding='utf-8')
        text_pdf, scan_pdf = tmp_path / 'text.pdf', tmp_path / 'scan.pdf'
        text_pdf.write_bytes(_build_minimal_pdf(['Chuong 1 Noi dung chinh duoc de cap tai trang 1 voi nhieu thong tin cua cuon sach.']))
        scan_pdf.write_bytes(_build_minimal_pdf(['', '']))
        model_dir = tmp_path / 'tiny-model'
        model_dir.mkdir()
        vocab = model_dir / 'vocab.txt'
        vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nnoi\ndung\nchinh\n', encoding='utf-8')
        BertTokenizer(vocab_file=str(vocab)).save_pretrained(model_dir)
        BertModel(BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=32)).save_pretrained(model_dir)
        bin_dir = tmp_path / 'bin'
        bin_dir.mkdir()
        pytest_stub = bin_dir / 'pytest'
        pytest_stub.write_text('#!/bin/sh\nexit 0\n')
        pytest_stub.chmod(0o755)
        out = tmp_path / 'production'
        url = f'http://127.0.0.1:{model_server.server_port}'
        env = {**os.environ, 'PATH': str(bin_dir) + os.pathsep + os.environ['PATH'],
               'OUT_DIR': str(out), 'SAFE_DIR': str(safe), 'CONTROVERSIAL_DIR': str(controversial),
               'THINK_SERVER': url, 'DECIDER_URL': url, 'BOOKSUM_API_URL': api_url,
               'BGE_M3_PATH': str(model_dir), 'BGE_PYTHON': sys.executable,
               'TEXT_PDF': str(text_pdf), 'SCAN_PDF': str(scan_pdf),
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
               'PYTHONPATH': str(HARNESS.parents[1]) + os.pathsep + os.environ.get('PYTHONPATH', '')}
        command = ['bash', str(HARNESS / 'run_b200_suite.sh'), '--phase', 'full', '--profile', 'smoke']
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
        validate_run.validate_bge(out)
        validate_run.validate_bundle(out)
        assert '[PASS] 4_pdf_scan_ocr_handling' in (out / 'api_acceptance.log').read_text()
        assert (tmp_path / 'production_snapshot.tar.gz').exists()
        subprocess.run(['sha256sum', '-c', 'production_snapshot.tar.gz.sha256'], cwd=tmp_path, check=True, capture_output=True)
        retry = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
        assert retry.returncode == 0, retry.stdout + retry.stderr
        # Missing OCR must stop the run before expensive dataset construction/inference.
        service.indexer.ocr_adapter = None
        missing_ocr_scan = tmp_path / 'scan-without-ocr.pdf'
        missing_ocr_scan.write_bytes(_build_minimal_pdf(['', '', '']))
        failed_out = tmp_path / 'missing-ocr'
        failed = subprocess.run(command, env={**env, 'OUT_DIR': str(failed_out), 'SCAN_PDF': str(missing_ocr_scan)},
                                capture_output=True, text=True, timeout=180)
        assert failed.returncode != 0
        assert '[FAIL] 4_pdf_scan_ocr_handling' in failed.stdout
        assert not (failed_out / 'results.jsonl').exists()
        assert not (failed_out / 'manifest.json').exists()
    finally:
        api_server.shutdown()
        api_server.server_close()
        service.close()
        model_server.shutdown()
        model_server.server_close()
        model_thread.join()


def test_judge_failure_is_reported_and_retry_completes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / 'judge_bundle'
    bundle.mkdir()
    task = {'task_id': 'one', 'task_type': 'multi_cand_quality', 'split': 'SAFE',
            'mode': 'sequential', 'book_id': 'book', 'candidates': [
                {'label': 'A', 'sample_uid': 'a', 'system': 'a', 'summary': 'summary'}]}
    evidence = {'book_id': 'book', 'book_name': 'book', 'split': 'SAFE', 'in_words': 10}
    (bundle / 'judge_tasks.jsonl').write_text(json.dumps(task) + '\n')
    (bundle / 'books_evidence.jsonl').write_text(json.dumps(evidence) + '\n')
    monkeypatch.setattr(luna_judge, '_call_openai_judge', lambda *_args, **_kwargs: {'parsed': {'candidates': {}}, 'usage': {}})
    monkeypatch.setattr(luna_judge.time, 'sleep', lambda _seconds: None)
    with pytest.raises(RuntimeError, match='judge tasks failed'):
        luna_judge.run_luna_judge(tmp_path, '', 'test', 'mock', 1, 1, True, False)
    assert (tmp_path / 'luna_scores.jsonl').read_text() == ''
    luna_judge.run_luna_judge(tmp_path, '', '', 'mock', 1, 1, True, True)
    validate_run.validate_judge(tmp_path)


def test_source_checksum_detects_change_and_utf8_bom(tmp_path: Path) -> None:
    book = tmp_path / 'book.txt'
    book.write_bytes(b'\xef\xbb\xbfline one\r\nline two\r\n')
    content = book.read_bytes().decode('utf-8-sig').strip()
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'books': [{'book_path': str(book),
                                               'book_sha256': hashlib.sha256(content.encode()).hexdigest()}]}))
    validate_run.validate_sources(manifest)
    book.write_text('changed')
    with pytest.raises(ValueError, match='Source book changed'):
        validate_run.validate_sources(manifest)


def test_bge_validation_rejects_missing_and_nonfinite_scores(tmp_path: Path) -> None:
    record = {'sample_uid': 'book', 'status': 'ok', 'mode': 'sequential'}
    (tmp_path / 'results.jsonl').write_text(json.dumps(record) + '\n')
    coverage_path = tmp_path / 'bge_coverage.jsonl'
    coverage_path.write_text('')
    with pytest.raises(ValueError, match='1 missing'):
        validate_run.validate_bge(tmp_path)
    row = {'sample_uid': 'book', 'head_cov': float('nan'), 'mid_cov': 0.5,
           'tail_cov': 0.5, 'min_section_cov': 0.5}
    coverage_path.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='Invalid BGE score'):
        validate_run.validate_bge(tmp_path)
