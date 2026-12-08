"""Score frozen facts and reference overlap without using the generator as judge."""

from collections import defaultdict
import argparse
import csv
from hashlib import sha256
import json
import re
from pathlib import Path
from statistics import mean, median
import unicodedata

from markdown_it import MarkdownIt
from rouge_score import rouge_scorer


DATA = Path(__file__).resolve().parent / 'dataset'
WORD_RE = re.compile(r"[\w]+(?:['’-][\w]+)*")
PARSER = MarkdownIt('commonmark').enable('table')
ROUGE = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
METHODS = ('pyramid', 'direct', 'map768', 'map1536', 'lead')
BLIND_CASES = ('fiction-door','politics-brook','technical-falcon')


def normalized(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace('–','-').replace('—','-')
    return re.sub(r'[\t ]+', ' ', text)


def visible(text):
    return re.sub(r'<!--.*?-->', '', text, flags=re.S).strip()


def narrative(text):
    return re.sub(r'(?m)^ {0,3}#{1,6}[ \t].*$', '', visible(text))


def find_answer(row, text):
    matches = [list(re.finditer(pattern, text, re.I)) for pattern in row['patterns']]
    if not all(matches):
        return None
    # Limit matches to one local span so separate rows/statements do not usually combine.
    options = [m for group in matches for m in group]
    for m in sorted(options, key=lambda match: match.start()):
        group = [next((a for a in alternatives if m.start() <= a.start() < m.start()+280), None)
                 for alternatives in matches]
        if all(group):
            finish = max(a.end() for a in group)
            return text[m.start():finish]
    return None


def score(text, case):
    body = narrative(text)
    lowered = normalized(body)
    facts = []
    for row in case['facts']:
        contradiction = next((m.group() for pattern in row['contradictions']
                              if (m := re.search(pattern, lowered, re.I))), None)
        hit = find_answer(row, lowered)
        facts.append({'question': row['question'], 'answer': row['answer'],
                      'status': 'contradicted' if contradiction else 'present' if hit else 'missing',
                      'critical': row['critical'], 'match': contradiction or hit,
                      'source_evidence': row['evidence']})
    ro = ROUGE.score(case['reference'], body)
    tokens = PARSER.parse(visible(text))
    headings = [tokens[i+1].content for i,t in enumerate(tokens[:-1])
                if t.type == 'heading_open' and t.tag == 'h2' and tokens[i+1].type == 'inline']
    counts = len(WORD_RE.findall(visible(text)))
    if case['headings']:
        structure = [normalized(x).strip() for x in headings] == [normalized(x).strip() for x in case['headings']]
    else:
        structure = len(headings) == case['min_sections']
        if case['required_last_heading']:
            structure = structure and normalized(headings[-1]).strip() == normalized(case['required_last_heading'])
    critical = [x for x in facts if x['critical']]
    protected = [block.strip() in visible(text) for block in case['protected_blocks']]
    return dict(
        words=counts, source_words=len(WORD_RE.findall((DATA / case['source_text']).read_text())),
        fact_recall=mean(x['status']=='present' for x in facts),
        critical_recall=mean(x['status']=='present' for x in critical),
        contradictions=sum(x['status']=='contradicted' for x in facts),
        critical_contradictions=sum(x['status']=='contradicted' for x in critical),
        length_pass=case['min_words'] <= counts <= case['max_words'],
        heading_pass=structure, headings=headings, protected_hits=sum(protected), protected_total=len(protected),
        rouge1=ro['rouge1'].fmeasure, rouge2=ro['rouge2'].fmeasure, rougeL=ro['rougeL'].fmeasure, facts=facts,
    )


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def aggregate(rows):
    paired = []
    keys = sorted({(x['method'], group) for x in rows for group in ('all', x['genre'])})
    for method, genre in keys:
        peers = [x for x in rows if x['method']==method and (genre=='all' or x['genre']==genre)]
        usable = [x for x in peers if x['published']]
        drawable = [x for x in peers if x['metrics'] is not None]
        record = {
            'method': method, 'genre': genre, 'attempted': len(peers), 'delivered': len(usable),
            'text_with_drafts': len(drawable),
            'input_tokens': sum(x['input_tokens'] for x in peers),
            'output_tokens': sum(x['output_tokens'] for x in peers),
            'requests': sum(x['requests'] for x in peers),
            'truncations': sum(x['truncated_requests'] for x in peers),
            'median_wall_seconds': median(x['wall_seconds'] for x in peers),
        }
        for field in ('fact_recall','critical_recall','rouge1','rouge2','rougeL','length_pass','heading_pass'):
            record[field + '_end_to_end'] = sum(x['metrics'][field] for x in usable) / len(peers)
            record[field + '_with_drafts'] = mean(x['metrics'][field] for x in drawable) if drawable else None
        record['reported_contradictions'] = sum(x['metrics']['contradictions'] for x in drawable)
        record['reported_critical_contradictions'] = sum(x['metrics']['critical_contradictions'] for x in drawable)
        record['protected_delivered'] = sum(x['metrics']['protected_hits'] for x in usable)
        record['protected_applicable'] = sum(x['protected_expected'] for x in peers)
        paired.append(record)
    return paired


def blind_package(rows, run_dir, out):
    cases = defaultdict(list)
    for row in rows:
        if row['case_id'] not in BLIND_CASES or row['metrics'] is None:
            continue
        opaque = sha256(('t4-audit-v1/' + row['case_id'] + '/' + row['method']).encode()).hexdigest()[:7]
        cases[row['case_id']].append({'label': opaque, 'method': row['method'],
                                     'file': row['artifact'], 'published': row['published']})
    mapping = {}
    for case_id, entries in cases.items():
        visible_entries = []
        for entry in sorted(entries, key=lambda item: item['label']):
            raw = (run_dir / entry['file']).read_text()
            visible_entries.append('## ' + entry['label'] + '\n\n' + raw)
            mapping[entry['label']] = dict(case_id=case_id, method=entry['method'],
                                           artifact=entry['file'], published=entry['published'])
        (out/f'blind-{case_id}.md').write_text('\n\n'.join(visible_entries))
    json_write(out/'blind-key.json', mapping)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    dataset=json.loads((DATA/'manifest.json').read_text())
    cases={x['id']:x for x in dataset['cases']}
    args.output.mkdir(parents=True, exist_ok=True)
    rows=[]
    guards=[]
    quality_auto=[]
    results=sorted((args.run_dir/'cases').glob('*/result.json'))
    for path in results:
        r=json.loads(path.read_text())
        if r['method']=='guard':
            guards.append(dict(case_id=r['case_id'],status_code=r.get('status_code'),
                               state=r.get('finish_state'),error=r.get('error_message')))
            continue
        case=cases[r['case_id']]
        text=(args.run_dir/r['artifact']).read_text() if r.get('artifact') else None
        selected={k:r.get(k) for k in ('case_id','method','published','artifact','finish_state','summary_verdict',
                                       'findings','requests','truncated_requests','input_tokens','output_tokens',
                                       'source_chunks','wall_seconds','input_truncated','omitted_source_tokens',
                                       'error_message','executed_merges','merge_fan_in','executed_merge_depth',
                                       'finish_section_status')}
        selected.update(genre=case['genre'],mode=case['mode'],
                        protected_expected=len(case['protected_blocks']), metrics=score(text,case) if text else None)
        if selected['method']=='auto':
            quality_auto.append(selected)
        else:
            rows.append(selected)
    aggregates=aggregate(rows)
    json_write(args.output/'case_metrics.json', sorted(rows,key=lambda x:(x['case_id'],x['method'])))
    json_write(args.output/'aggregate.json', aggregates)
    json_write(args.output/'guards.json', guards)
    json_write(args.output/'auto_diagnostic.json', quality_auto)
    if aggregates:
        with (args.output/'aggregate.csv').open('w', newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(aggregates[0]))
            writer.writeheader()
            writer.writerows(aggregates)
    blind_package(rows,args.run_dir,args.output)
    print('Scored',len(rows),'case/method pairs;',len(guards),'guard tests;',len(quality_auto),'AUTO tests')
    for row in aggregates:
        if row['genre']=='all':
            print(row['method'],row['delivered'],row['attempted'],
                  round(row['fact_recall_end_to_end'],3),row['fact_recall_with_drafts'])


if __name__=='__main__':
    main()
