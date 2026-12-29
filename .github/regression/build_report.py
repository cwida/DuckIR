"""Writes the timed runs of test_runner.py --verbose logs to a CSV and inlines that CSV and the recall of
measure_recall.py into report_template.html. Prints the conclusion of the report's check, then its title: the counts of
failed geomean gates, failures, regressions, improvements and recall drops, by the limits of the template.

usage: python3 build_report.py <samples.csv> <report.html> <pull request URL> <runner-THREADS.log | recall.csv>...
"""
import os
import re
import sys
from math import exp, fsum, log
from statistics import median

samples_path, report_path, pr_url, *paths = sys.argv[1:]
# The logs come from the PR's code, so only names and numbers of the expected shapes reach the HTML.
NAME = r'[\w/.-]+'
GROUP = re.compile(rf'::group::raw output: (Base|PR) ({NAME})$')
FAILED = re.compile(rf'Failed to run benchmark ({NAME})')
RECALL = re.compile(rf'({NAME}),(base|pr),([01]\.\d{{4}}|failed)')
# (benchmark, threads) -> side -> the seconds of each run, the initial and the confirmation runs alike.
runs = {}
failed = set()
for log_path in (path for path in paths if path.endswith('.log')):
    threads = re.search(r'runner-(\d+)\.log$', log_path)[1]
    side = None
    for line in open(log_path):
        if match := GROUP.search(line):
            side, benchmark = match[1].lower(), match[2]
        elif line.startswith('::endgroup::'):
            side = None
        elif side and (match := re.fullmatch(re.escape(benchmark) + r'\t\d+\t(\d+\.?\d*)', line.rstrip())):
            runs.setdefault((benchmark, threads), {'base': [], 'pr': []})[side].append(match[1])
        elif match := FAILED.match(line):
            failed.add((match[1], threads))

# A failed run on either side fails the benchmark, also when the PR side still ran.
failed |= {key for key, sides in runs.items() if not all(sides.values())}
rows = ['benchmark,threads,side,seconds']
for benchmark, threads in failed:
    rows.append(f'{benchmark},{threads},failed,')
for (benchmark, threads), sides in runs.items():
    if (benchmark, threads) in failed:
        continue
    rows += [f'{benchmark},{threads},{side},{seconds}' for side, values in sides.items() for seconds in values]
samples = '\n'.join(rows) + '\n'
open(samples_path, 'w').write(samples)

# benchmark -> side -> its recall@10, or 'failed'.
recalls = {}
for recall_path in (path for path in paths if path.endswith('.csv')):
    for line in open(recall_path):
        if match := RECALL.fullmatch(line.rstrip()):
            recalls.setdefault(match[1], {})[match[2]] = match[3]
failed_recalls = [benchmark for benchmark, sides in recalls.items() if 'failed' in sides.values()]
# A search that only one side has is left out: the other side's run failed, which has its own row.
measured = {benchmark: sides for benchmark, sides in recalls.items() if len(sides) == 2 and 'failed' not in sides.values()}
rows = ['benchmark,side,recall'] + [f'{benchmark},failed,' for benchmark in failed_recalls]
for benchmark, sides in measured.items():
    rows += [f'{benchmark},{side},{recall}' for side, recall in sides.items()]
recall_csv = '\n'.join(rows) + '\n'

template = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report_template.html')).read()
open(report_path, 'w').write(template
                             .replace('/*__SAMPLES_CSV__*/', samples.replace('</', '<\\/'))
                             .replace('/*__RECALLS_CSV__*/', recall_csv.replace('</', '<\\/'))
                             .replace('/*__PR_URL__*/', pr_url)
                             .replace('/*__PR_NUMBER__*/', pr_url.rstrip('/').rsplit('/', 1)[-1]))

medians = {key: {side: median(map(float, values)) for side, values in sides.items()}
           for key, sides in runs.items() if key not in failed}
changes = [m['pr'] / m['base'] - 1 for m in medians.values()]
# A folder at one thread count fails the gate when the geomean of its medians rises by 10%: test_runner.py's own gate,
# but per folder, on all runs instead of the initial ones, and without its 50 ms limit.
groups = {}
for (benchmark, threads), m in medians.items():
    # No gate for concurrent clients until their noise on the CI runners is known.
    if '/concurrent/' in benchmark:
        continue
    group = groups.setdefault((os.path.dirname(benchmark), threads), {'base': [], 'pr': []})
    for side in ('base', 'pr'):
        group[side].append(m[side])
gates = 0
for group in groups.values():
    base, pr = (exp(fsum(map(log, group[side])) / len(group[side])) for side in ('base', 'pr'))
    gates += pr / base >= 1.1
drops = sum(round(float(sides['pr']) - float(sides['base']), 4) <= -0.005 for sides in measured.values())
# The conclusion of the report's check, then its title.
print('failure' if gates or failed or failed_recalls or drops else 'success')
print(f'{gates} failed geomean gates, {len(failed) + len(failed_recalls)} failed, {sum(c >= 0.1 for c in changes)} '
      f'regressions and {sum(c <= -0.1 for c in changes)} improvements of 10% or more'
      + (f', {drops} recall drops of 0.5 points or more' if recalls else ''))
