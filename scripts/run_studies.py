"""Trains the models of the studies in recount/studies.py. Results: results/<study>.jsonl, one JSON object per training.

usage: python scripts/run_studies.py [STUDY ...] [--processes N] [--networks NUMBER ...]
Without a study, all studies are carried out one after another. Finished settings are skipped, so the script can be stopped and started again."""
import argparse

import _path  # noqa: F401
from recount.runner import run
from recount.studies import STUDIES

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('studies', nargs='*', metavar='STUDY', help=', '.join(STUDIES))
p.add_argument('--processes', type=int, default=1)
p.add_argument('--networks', type=int, nargs='*', help='only networks with these numbers')
a = p.parse_args()
unknown = set(a.studies) - set(STUDIES)
if unknown:
    p.error(f'unknown studies: {", ".join(sorted(unknown))}')
for s in a.studies or STUDIES:
    run(s, a.processes, a.networks)
