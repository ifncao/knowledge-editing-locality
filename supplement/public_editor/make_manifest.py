"""Freeze the ROME case set and relation inventories before inspecting model behavior."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

PREFIX = 'cf-rome-locality-20261121-v1|'
SOURCE_HASH = 'd017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f'


def build(source):
    assert hashlib.sha256(source).hexdigest() == SOURCE_HASH
    cases = json.loads(source)
    rosters = collections.defaultdict(set)
    spellings = collections.defaultdict(set)
    for item in cases:
        request = item['requested_rewrite']
        for name in ['target_true', 'target_new']:
            obj = request[name]
            rosters[request['relation_id']].add(obj['str'])
            spellings[obj['id']].add(obj['str'])
    exclusions = collections.Counter()
    selected = []
    for item in cases:
        req = item['requested_rewrite']
        old, new = (req[n] for n in ['target_true', 'target_new'])
        if old['str'] == new['str'] or old['id'] == new['id']:
            exclusions['same_focal'] += 1
            continue
        if len(rosters[req['relation_id']] - {old['str'], new['str']}) < 5:
            exclusions['short_roster'] += 1
            continue
        if req['prompt'].count('{}') != 1 or not item['paraphrase_prompts'] or not item['neighborhood_prompts']:
            exclusions['incomplete'] += 1
            continue
        prompts = [req['prompt'].format(req['subject']), *item['paraphrase_prompts'], *item['neighborhood_prompts']]
        if any(not p or p.rstrip() != p for p in prompts):
            exclusions['trailing_space'] += 1
            continue
        selected.append({k: item[k] for k in ['case_id','requested_rewrite','paraphrase_prompts','neighborhood_prompts']})
    def key(item):
        return hashlib.sha256((PREFIX + str(item['case_id'])).encode('ascii')).hexdigest(), item['case_id']
    eligible=len(selected)
    selected=sorted(selected,key=key)[:128]
    ids={c['requested_rewrite'][x]['id'] for c in selected for x in ['target_true','target_new']}
    relations={c['requested_rewrite']['relation_id'] for c in selected}
    return dict(source_sha256=SOURCE_HASH,sort_prefix=PREFIX,total_cases=len(cases),eligible=eligible,excluded=dict(exclusions),cases=selected,rosters={r:sorted(rosters[r]) for r in sorted(relations)},spellings={k:sorted(spellings[k]) for k in sorted(ids)})

if __name__ == '__main__':
    a=argparse.ArgumentParser();a.add_argument('source',type=Path);a.add_argument('output',type=Path);a=a.parse_args()
    result=build(a.source.read_bytes());a.output.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n');print(len(result['cases']),result['eligible'],result['excluded'])
