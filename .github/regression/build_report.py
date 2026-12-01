"""Writes the timed runs of test_runner.py --verbose logs to a CSV and inlines that CSV into report_template.html.
Prints the counts of failed geomean gates, failures, regressions and improvements, by the LIMIT of the template, as the
title of the report's check.

usage: python3 build_report.py <samples.csv> <report.html> <pull request URL> <runner-THREADS.log>...
"""
import os
import re
import sys
from math import exp, fsum, log
from statistics import median

samples_path, report_path, pr_url, *log_paths = sys.argv[1:]
# The logs come from the PR's code, so only names and numbers of the expected shapes reach the HTML.
NAME = r'[\w/.-]+'
GROUP = re.compile(rf'::group::raw output: (Base|PR) ({NAME})$')
# test_runner.py judges a benchmark outside the noise on the confirmation runs that follow this line, and computes the
# geomean of its CI gate from the initial runs of every benchmark.
CONFIRMING = re.compile(rf'initial: ({NAME}): .*confirming')
FAILED = re.compile(rf'Failed to run benchmark ({NAME})')
# (benchmark, threads) -> phase -> side -> the seconds of each run.
runs = {}
confirming = set()
failed = set()
for log_path in log_paths:
    threads = re.search(r'runner-(\d+)\.log$', log_path)[1]
    side = None
    for line in open(log_path):
        if match := GROUP.search(line):
            side, benchmark = match[1].lower(), match[2]
        elif line.startswith('::endgroup::'):
            side = None
        elif side and (match := re.fullmatch(re.escape(benchmark) + r'\t\d+\t(\d+\.?\d*)', line.rstrip())):
            key = (benchmark, threads)
            phase = 'confirmation' if key in confirming else 'initial'
            runs.setdefault(key, {}).setdefault(phase, {'base': [], 'pr': []})[side].append(match[1])
        elif match := CONFIRMING.match(line):
            confirming.add((match[1], threads))
        elif match := FAILED.match(line):
            failed.add((match[1], threads))

# A failed run on either side fails the benchmark, also when the PR side still ran.
failed |= {key for key, phases in runs.items() if not all(phases['initial'].values())}
rows = ['benchmark,threads,phase,side,seconds']
for benchmark, threads in failed:
    rows.append(f'{benchmark},{threads},failed,,')
for (benchmark, threads), phases in runs.items():
    if (benchmark, threads) in failed:
        continue
    for phase, sides in phases.items():
        rows += [f'{benchmark},{threads},{phase},{side},{seconds}' for side, values in sides.items() for seconds in values]
samples = '\n'.join(rows) + '\n'
open(samples_path, 'w').write(samples)

template = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report_template.html')).read()
open(report_path, 'w').write(template
                             .replace('/*__SAMPLES_CSV__*/', samples.replace('</', '<\\/'))
                             .replace('/*__PR_URL__*/', pr_url)
                             .replace('/*__PR_NUMBER__*/', pr_url.rstrip('/').rsplit('/', 1)[-1]))

judged = [phases.get('confirmation', phases['initial']) for key, phases in runs.items() if key not in failed]
changes = [median(map(float, sides['pr'])) / median(map(float, sides['base'])) - 1 for sides in judged]
# test_runner.py fails a job, i.e. one folder at one thread count, when the geomean of its initial medians rises by 10%
# or by 50 ms.
initial_medians = {}
for (benchmark, threads), phases in runs.items():
    if (benchmark, threads) not in failed:
        group = initial_medians.setdefault((os.path.dirname(benchmark), threads), {'base': [], 'pr': []})
        for side in ('base', 'pr'):
            group[side].append(median(map(float, phases['initial'][side])))
gates = 0
for group in initial_medians.values():
    base, pr = (exp(fsum(map(log, group[side])) / len(group[side])) for side in ('base', 'pr'))
    gates += pr / base >= 1.1 or pr - base >= 0.05
print(f'{gates} failed geomean gates, {len(failed)} failed, {sum(c >= 0.1 for c in changes)} regressions and '
      f'{sum(c <= -0.1 for c in changes)} improvements of 10% or more')
