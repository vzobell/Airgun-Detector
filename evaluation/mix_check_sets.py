"""Mix a site's silent windows into its main check set, so the reviewer cannot tell them apart.

    python mix_check_sets.py check_GC_all check_GC_all_silent [--seed 3]

The windows of both sets go into the first set in a random order and are
numbered again (C001, C002, ...); the second set is then removed. The kind each
window was drawn from stays in windows.csv (condition_guess, not shown by
review_marks) so compare_check_set.py can still weight it. Both sets must be
drawn from the same run (same pools.csv) and not reviewed yet.
"""
import argparse
import csv
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("main")
ap.add_argument("extra")
ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args()
d1, d2 = os.path.join(HERE, a.main), os.path.join(HERE, a.extra)

for d in (d1, d2):
    for f in ("review.csv", "truth.csv"):
        if os.path.exists(os.path.join(d, f)):
            raise SystemExit("%s has been reviewed already (%s); not mixing" % (os.path.basename(d), f))
if open(os.path.join(d1, "pools.csv")).read() != open(os.path.join(d2, "pools.csv")).read():
    raise SystemExit("pools.csv differs: the two sets are not from the same run")

wins, picks = [], {}
for d in (d1, d2):
    tag = os.path.basename(d)
    for r in csv.DictReader(open(os.path.join(d, "windows.csv"))):
        wins.append((tag, r))
    for r in csv.DictReader(open(os.path.join(d, "picks.csv"))):
        picks.setdefault((tag, r["window"]), []).append(r["time_s"])
keys = {(r["file"], r["start_segment"]) for _, r in wins}
assert len(keys) == len(wins), "the two sets share windows"

order = np.random.default_rng(a.seed).permutation(len(wins))
fields = list(wins[0][1].keys())
with open(os.path.join(d1, "windows.csv"), "w", newline="") as fw, open(os.path.join(d1, "picks.csv"), "w", newline="") as fp:
    cw, cp = csv.DictWriter(fw, fieldnames=fields), csv.writer(fp)
    cw.writeheader()
    cp.writerow(["window", "shot", "time_s"])
    for k, i in enumerate(order):
        tag, r = wins[i]
        new = "C%03d" % (k + 1)
        ts = picks.get((tag, r["window"]), [])
        cw.writerow(dict(r, window=new))
        cp.writerows([[new, j + 1, t] for j, t in enumerate(ts)])
shutil.rmtree(d2)
print("%d windows mixed into %s in random order; %s removed" % (len(wins), a.main, a.extra))
