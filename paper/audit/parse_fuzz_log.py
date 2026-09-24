"""
Rebuild paper/audit/fuzz_results.json from a saved fuzz log.

    python paper/audit/parse_fuzz_log.py paper/audit/fuzz_log.txt 777

fuzz.py prints one line per round with the count of every failure class in
that round, and labels each round in-range or stretched. This script sums those
lines per range, so the JSON can be recovered from the log alone. (It exists
because the seed-777 run was made before fuzz.py wrote its JSON directly.)
"""

import collections
import json
import os
import re
import sys

path = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else None
by_range = {"in-range": collections.Counter(), "stretched": collections.Counter()}
n_range = collections.Counter()
rounds = 0
for line in open(path, encoding="utf-8"):
    m = re.match(r"round (\d+)/(\d+) \((in-range|stretched x1\.3), (\d+) cars\): (.*)$", line.strip())
    if not m:
        continue
    rounds += 1
    rng = "in-range" if m.group(3) == "in-range" else "stretched"
    n_range[rng] += int(m.group(4))
    body = m.group(5)
    if body == "all invariants held":
        continue
    for item in body.split(", "):
        key, count = item.rsplit("=", 1)
        by_range[rng][key] += int(count)
total = collections.Counter()
for c in by_range.values():
    total.update(c)
out = dict(seed=seed, rounds=rounds, per_round=n_range["in-range"] // max(rounds // 2, 1),
           n=sum(n_range.values()), n_by_range=dict(n_range),
           by_range={r: dict(c) for r, c in by_range.items()}, total=dict(total),
           source=os.path.basename(path))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuzz_results.json"),
          "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
