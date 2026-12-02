"""Compare frozen S3 predictions, joining the labels only after inference."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

run = Path(__file__).resolve().parent
hw4 = run.parent
system = 'S3_evidence_hybrid'


def load(path, field, system_filter=False):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if not system_filter or r['system'] == system]
    result = {r['example_id']: float(r[field]) for r in rows}
    if len(rows) != 40 or len(result) != 40:
        raise ValueError(f'Expected 40 unique records in {path}')
    return result


old = load(hw4 / 'judge_v2/scores.csv', 'overall_badness', True)
new = load(run / 'scores.csv', 'overall_badness', True)
gold = load(hw4.parent / 'hw2/data/tau_bench_hw2_gold.csv', 'gold_bad')
assert old.keys() == new.keys() == gold.keys()
rows = []
for key, y in gold.items():
    p, q = old[key], new[key]
    before, after = (p-y)**2, (q-y)**2
    rows.append(dict(example_id=key, label=int(y), old_p=p, new_p=q,
                     old_brier=before, new_brier=after, delta=after-before))
with (run / 'paired_brier.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for label in [None, 0, 1]:
    group = [r for r in rows if label is None or r['label'] == label]
    print(label, len(group), {k: round(mean(r[k] for r in group), 7)
                              for k in ['old_p','new_p','old_brier','new_brier','delta']})
    print('P>=0.5', [sum(r[k]>=0.5 for r in group) for k in ['old_p','new_p']])
print(Counter('better' if r['delta'] < 0 else 'worse' if r['delta'] > 0 else 'same' for r in rows))
for r in sorted(rows, key=lambda r:r['delta']):
    print(r['example_id'],r['label'],r['old_p'],r['new_p'],round(r['delta'],6))
