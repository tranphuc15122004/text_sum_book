"""Run product and baseline summaries with one loopback Qwen runtime."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import httpx

from src.config.settings import Settings
from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.llm.token_budget import HuggingFaceTokenCounter
from src.llm.vllm_client import SharedVLLMClient
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import BookCategory, ModelContextProfile, ProcessInput, SummaryMode, TaskContextBudget
from src.pipeline import summarize_book


HERE = Path(__file__).resolve().parent
DATA = HERE / 'dataset'
METHODS = ['pyramid', 'direct', 'map768', 'map1536', 'lead']
CHECKER_SCHEMA = (
    'Return one compact JSON object. Exact schema: '
    '{"reviewed_units":[{"unit_id":"exact input ID","draft_quote":"exact input unit text",'
    '"contains_factual_claims":true}],"claims":[{"draft_unit_id":"exact input ID",'
    '"claim":"one factual statement","status":"supported","evidence":'
    '[{"source_ref":"exact allowed L0 source path","quote":"short verbatim source span"}]}],'
    '"requirements":[],"verified_sources":[],"findings":[]}. '
    'Every reviewed unit needs its own entry. For a nonfactual unit use false. Use unsupported and an empty evidence '
    'array if actual source text does not support a claim. For each listed requirement use '
    '{"requirement_id":"actual ID","status":"verified or unsupported or missing","source_refs":["actual source path"]}. '
    'Use one short source quote per supported claim. Keep verified_sources empty unless needed for a requirement. '
    'Never return the evidence text or extra keys such as review_units, source_path within claims, or annotations. '
    'Start with { and end with }.'
)
CONTEXT = 8192


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class TraceClient(SharedVLLMClient):
    def __init__(self, port, key, settings, out, *, schema_pilot=False):
        url = f'http://127.0.0.1:{port}/{key}/v1'
        super().__init__(url, settings.model_name, model_revision=settings.model_revision,
                         timeout_seconds=900, max_retries=0, client_factory=self.open_client)
        self.out = out
        self.rows = []
        self.schema_pilot = schema_pilot

    def chat_result(self, messages, *, max_output_tokens):
        if self.schema_pilot and messages[0]['content'].startswith('QUALITY_CHECK.'):
            messages = [{**messages[0], 'content': messages[0]['content']+'\n'+CHECKER_SCHEMA}, *messages[1:]]
        return super().chat_result(messages, max_output_tokens=max_output_tokens)

    def open_client(self, **kwargs):
        return httpx.Client(**kwargs, event_hooks={'response': [self.record]})

    def record(self, response):
        response.read()
        payload = json.loads(response.request.content)
        answer = response.json()
        row = {
            'request_number': len(self.rows) + 1,
            'instruction': payload['messages'][0]['content'].splitlines()[0],
            'max_output_tokens': payload['max_tokens'],
            'seed': payload['seed'],
            'messages': payload['messages'],
            'http_status': response.status_code,
            'usage': answer.get('usage'),
            'batch': answer.get('batch'),
            'finish_reason': answer['choices'][0]['finish_reason'] if 'choices' in answer else None,
            'output': answer['choices'][0]['message']['content'] if 'choices' in answer else answer,
        }
        self.rows.append(row)
        with self.out.open('a', encoding='utf-8') as log:
            log.write(json.dumps(row, ensure_ascii=False) + '\n')


def word_count(text):
    return len(re.findall(r"[\w]+(?:['’-][\w]+)*", text))


def lead(source, maximum):
    remaining = maximum
    selected = []
    for line in source.splitlines():
        if not line.strip():
            continue
        words = line.split()
        if len(words) <= remaining:
            selected.append(line)
            remaining -= len(words)
        else:
            clauses = re.split(r'(?<=[.!?])\s+', line)
            for sentence in clauses:
                length = word_count(sentence)
                if length > remaining:
                    break
                selected.append(sentence)
                remaining -= length
            break
    return '\n\n'.join(selected)


def compose_prompt(case, text):
    mode = case['mode']
    if case['headings']:
        structure = 'Use the following level-2 section headings in order: ' + ' | '.join(case['headings'])
    elif mode == 'SYNTHESIZED_STRUCTURE':
        structure = 'Write four level-2 thematic sections. The fourth heading must be ' + case['required_last_heading']
    else:
        structure = 'Use level-2 headings matching source chapters in their source order.'
    lower, upper = case['min_words'], case['max_words']
    request = (
        f'Write an English Markdown summary between {lower} and {upper} words, including headings. {structure} '
        'Keep essential source facts, qualifications, figures, and causal statements. Include essential formulas and '
        'tables verbatim when present. Ground the summary in the supplied text. Output only the summary.'
    )
    return [
        {'role': 'system', 'content': request},
        {'role': 'user', 'content': text},
    ]


def baseline(case, source, method, counter, client):
    if method == 'lead':
        return lead(source, case['max_words']), {'input_truncated': False, 'source_chunks': 1,
                                                'finish_reason': None}
    tokenizer = counter.tokenizer
    encoded = tokenizer.encode(source, add_special_tokens=False)
    if method == 'direct':
        budget = 700
        empty = compose_prompt(case, '')
        room = CONTEXT - budget - counter.count_messages(empty) - 12
        cap = min(room, len(encoded))
        evidence = source if cap == len(encoded) else tokenizer.decode(encoded[:cap])
        answer = client.chat_result(compose_prompt(case, evidence), max_output_tokens=budget)
        return answer.text, {'input_truncated': cap < len(encoded), 'omitted_source_tokens': len(encoded)-cap,
                             'source_chunks': 1, 'finish_reason': answer.finish_reason}
    chunk_size = int(method[3:])
    chunks = [tokenizer.decode(encoded[i:i+chunk_size]) for i in range(0, len(encoded), chunk_size)]
    notes = []
    for chunk in chunks:
        messages = [{'role': 'system', 'content': 'Write compact factual notes for this document segment. '
                     'Keep names, important figures, qualifications, arguments and formulas. Output only notes.'},
                    {'role': 'user', 'content': chunk}]
        notes.append(client.chat_result(messages, max_output_tokens=240).text)
    levels = 0
    while counter.count_messages(compose_prompt(case, '\n\n'.join(notes))) + 700 > CONTEXT:
        packed = []
        for i in range(0, len(notes), 8):
            messages = [{'role': 'system', 'content': 'Merge these adjacent notes into factual evidence. '
                         'Keep important names, dates, numeric values, conclusions and their qualifications.'},
                        {'role': 'user', 'content': '\n\n'.join(notes[i:i+8])}]
            packed.append(client.chat_result(messages, max_output_tokens=420).text)
        if len(packed) >= len(notes):
            raise RuntimeError('fixed grouping cannot shrink to the endpoint window')
        notes = packed
        levels += 1
    answer = client.chat_result(compose_prompt(case, '\n\n'.join(notes)), max_output_tokens=700)
    return answer.text, {'input_truncated': False, 'source_chunks': len(chunks),
                         'merge_levels': levels, 'finish_reason': answer.finish_reason}


def run_product(case, method, case_id, settings, counter, client):
    request = ProcessInput(job_id=case_id, file_path=str(DATA / case['input']),
                           mode=SummaryMode[case.get('mode', 'QUICK_OVERVIEW')],
                           category_hint=BookCategory.AUTO if method == 'auto' else BookCategory(case.get('genre', 'general_fiction')),
                           user_prompt=case.get('prompt'))
    maximum = case.get('max_words', settings.max_output_words)
    phase_settings = replace(settings, max_output_words=maximum if request.user_prompt is None else settings.max_output_words)
    result = summarize_book(request, settings=phase_settings, counter=counter, client=client)
    info = asdict(result)
    text = info.pop('markdown')
    job = settings.jobs_dir / case_id
    ledger_path = job / '00_ACTIVE_LEDGER.md'
    ledger = StaticMemoryManager.read_frontmatter(ledger_path) if ledger_path.is_file() else {}
    info['ledger'] = ledger
    info['published'] = bool(result.final_path and result.final_path.is_file() and ledger.get('current_seam') == 'FINISH_COMPLETE')
    plan = job / 'pyramid/pyramid_plan.json'
    if plan.is_file():
        plan_info = json.loads(plan.read_text())
        info['source_chunks'] = len(plan_info['source_chunk_ids'])
        info['planned_merge_depth'] = plan_info['max_intermediate_levels']
    execution = job / 'pyramid/execution_plan.json'
    if execution.is_file():
        executed = json.loads(execution.read_text())
        merges = [n for n in executed['nodes'] if n['operation'] == 'merge']
        info['executed_merges'] = len(merges)
        info['merge_fan_in'] = sorted(set(len(n['child_ids']) for n in merges))
        info['executed_merge_depth'] = max((n['level'] for n in merges), default=0)
    summary = job / 'pyramid/summary_check.json'
    if summary.is_file():
        check = json.loads(summary.read_text())
        info['summary_verdict'] = check['verdict']
        info['summary_length'] = check['length']
        info['findings'] = dict(Counter(row['code'] for row in check['findings']))
        selected_path = job / check['draft_path']
    else:
        selected_path = job / 'pyramid/L4_drafts/L4_draft_v1.md'
    if text is None and selected_path.exists():
        info['draft_path'] = str(selected_path)
        raw = selected_path.read_text()
        text = raw.split('\n---\n', 1)[1] if raw.startswith('---\n') else raw
        text = re.sub(r'<!--.*?-->', '', text, flags=re.S).strip()
    finish_report = job / 'pyramid/finish_check.json'
    if finish_report.exists():
        f = json.loads(finish_report.read_text())
        info['finish_length'] = f['length']
        info['finish_section_status'] = [section['status'] for section in f['sections']]
    return text, info


def run_case(args, case, method, settings, counter, out):
    case_id = f"{case['id']}-{method}"
    directory = out / 'cases' / case_id
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / 'result.json'
    if result_path.exists():
        return json.loads(result_path.read_text())
    start = perf_counter()
    client = TraceClient(args.port, case_id, settings, directory / 'calls.jsonl',
                         schema_pilot=method=='pyramid-schema') if method != 'lead' else None
    try:
        if method in {'pyramid', 'pyramid-schema', 'pyramid-merge', 'auto', 'guard'}:
            text, info = run_product(case, method, case_id, settings, counter, client)
        else:
            source = (DATA / case['source_text']).read_text()
            text, info = baseline(case, source, method, counter, client)
            info['published'] = bool(text and info.get('finish_reason') != 'length')
        if text:
            filename = 'summary.md' if info['published'] else 'draft.md'
            (directory / filename).write_text(text.rstrip() + '\n')
            info['artifact'] = str((directory / filename).relative_to(out))
    except Exception as error:
        info = {'published': False, 'error_message': f'{type(error).__name__}: {error}'}
    rows = client.rows if client else []
    info.update(case_id=case['id'], method=method, wall_seconds=round(perf_counter()-start, 3),
                requests=len(rows), truncated_requests=sum(r['finish_reason']=='length' for r in rows),
                input_tokens=sum((r['usage'] or {}).get('prompt_tokens', 0) for r in rows),
                output_tokens=sum((r['usage'] or {}).get('completion_tokens', 0) for r in rows),
                batch_sizes=[(r['batch'] or {}).get('size') for r in rows])
    write_json(result_path, info)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runtime', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=18)
    parser.add_argument('--methods', nargs='+', choices=[*METHODS,'pyramid-schema','pyramid-merge'], default=METHODS)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--with-guards', action='store_true')
    parser.add_argument('--with-auto', action='store_true')
    args = parser.parse_args()
    runtime = json.loads(args.runtime.read_text())
    args.port = runtime['port']
    path = DATA / 'manifest.json'
    dataset = json.loads(path.read_text())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings(jobs_dir=out / 'jobs', local_files_only=True, target_chunk_tokens=1050,
                        max_output_tokens=1100, pyramid_context_profile_path=out / 'context_profile.json')
    counter = HuggingFaceTokenCounter.from_settings(settings)
    if runtime['template_sha256'] != counter.chat_template_sha256 or runtime['revision'] != settings.model_revision:
        raise RuntimeError('endpoint tokenizer or model identity mismatch')
    profile = ModelContextProfile(
        profile_id='t4-benchmark-provisional-v1', status='provisional', model_name=settings.model_name,
        model_revision=settings.model_revision, tokenizer_name=settings.tokenizer_name,
        tokenizer_revision=settings.tokenizer_revision, chat_template_sha256=counter.chat_template_sha256,
        endpoint_context_tokens=CONTEXT, prompt_versions=PyramidPromptBuilder.PROMPT_VERSIONS,
        task_budgets={name: TaskContextBudget(max_input_tokens=limit[0], max_new_tokens=limit[1])
                      for name,limit in dict(extract=(4000,480), merge=(780 if args.methods==['pyramid-merge'] else 5200,640),
                                             compose=(420 if args.methods==['pyramid-merge'] else 5200,780),
                                             outline=(4500,580), check=(6000,1050 if args.methods==['pyramid-schema'] else 768),
                                             finish=(4800,420)).items()},
    )
    write_json(settings.pyramid_context_profile_path, profile.model_dump(mode='json'))
    selected = [case for case in dataset['cases'] if args.cases is None or case['id'] in args.cases]
    for case in selected:
        for key in ('input','source_text'):
            if digest(DATA / case[key]) != case[key+'_sha256']:
                raise RuntimeError(f"changed frozen source {case['id']} {key}")
    write_json(out / 'run_config.json', {'runtime': runtime, 'settings': asdict(settings),
                                        'dataset_sha256': digest(path), 'cases': [c['id'] for c in selected],
                                        'methods': args.methods, 'workers': args.workers})
    jobs = [(c,'guard') for c in dataset['negative_cases']] if args.with_guards else []
    jobs.extend((case, method) for method in args.methods for case in selected)
    if args.with_auto:
        jobs.append((next(c for c in dataset['cases'] if c['id']=='fiction-door'), 'auto'))
    results = []
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for task in as_completed([pool.submit(run_case, args, case, method, settings, counter, out)
                                  for case, method in jobs]):
            data = task.result()
            results.append(data)
            print(f"{len(results)}/{len(jobs)}", data['case_id'], data['method'], data['published'],
                  data.get('finish_state'), data['requests'], data.get('error_message'), flush=True)
    write_json(out / 'results.json', sorted(results, key=lambda row: (row['method'],row['case_id'])))
    print('Run wall seconds', round(perf_counter()-start,2), flush=True)


if __name__ == '__main__':
    main()
