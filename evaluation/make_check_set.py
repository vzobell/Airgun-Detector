"""Make a review set from a deployment run, to check a detector's output by eye.

    python make_check_set.py <results folder> <set name> [--n 32] [--seed 1] [--after YYYY-MM-DD] [--before YYYY-MM-DD] [--only 1 2 3 4] [--exclude NAME ...] [--avoid SET ...]

    python make_check_set.py "F:/GOM/.../GOM_GC_15_AirgunDetections" check_GC_15

<results folder> holds the .mat files written by a detector for one deployment
(the original's layout: allSmpPts, rawStart, ...). Five-minute windows are
drawn at random from the files found there, a quarter from each of four kinds:
    no detections,  1 to 10,  11 to 30,  more than 30 detections in the window
so that both spare detections and missed shots can show up. The detections
become the starting marks. <results folder> may be a pattern, to draw one set
across several deployments (2010-2015 GofMX_ deployments are listed by name):
    python make_check_set.py "F:/GOM/.../GofMX_GC0*_AirgunDetections" check_GC_early
<results folder> may also be several patterns joined by commas, e.g.
    "F:/.../GofMX_DT*_AirgunDetections,F:/.../GOM_DT_*_AirgunDetections" --exclude GOM_DT_09_old
--avoid check_DT keeps a new set from reusing the windows of an earlier one.
--only draws from some kinds alone, e.g. --only 1 for windows with no
detections, to check how much the detector misses in its silent time.
The number of windows of each kind in the whole run goes to pools.csv, so
compare_check_set.py can weight each kind by how common it is.
Open the set with
    review_marks('<set name>')
and correct the marks; compare_check_set.py then reports how the detector did.

The set is written to evaluation/<set name>/ and is not a test or training
set: its windows were chosen by looking at the detector's own output.
"""
import argparse
import csv
import datetime
import glob
import os

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
FS, SEG, WIN_SEGS = 2000, 150000, 4
KINDS = [("no detections", 0, 0), ("1 to 10 detections", 1, 10), ("11 to 30 detections", 11, 30),
         ("more than 30 detections", 31, 10 ** 9)]



def windows(results, after=None, before=None, exclude=()):
    """All whole five-minute windows of the results, by kind: {kind: [(site, file, segment, time, n)]}, and the detections per file."""
    blocks = {k[0]: [] for k in KINDS}
    dets = {}
    folders = {d for pat in results.split(",") for d in glob.glob(pat.strip())}
    folders = [d for d in folders if not any(x in os.path.basename(d) for x in exclude)]
    files = sorted(p for d in folders for p in glob.glob(os.path.join(d, "*.mat")))
    for p in files:
        m = sio.loadmat(p)
        name = os.path.basename(p)[:-4] + ".x.wav"
        dep = os.path.basename(os.path.dirname(p)).replace("_AirgunDetections", "")
        site = dep[4:] if dep.startswith("GOM_") else dep   # GC_18 (folder GOM_GC_18), or GofMX_GC05
        raw = m["rawStart"]
        smp = m["allSmpPts"][:, 0] - 1 if m["allSmpPts"].size else np.zeros(0)
        dets[name] = smp
        n_seg = raw.shape[0]
        dur = np.ravel(m["rawDur"])
        starts = [datetime.datetime(int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4])) +
                  datetime.timedelta(seconds=float(r[5])) for r in raw]
        if np.allclose(dur, SEG / FS):
            # HARP: every raw file is one 75 s segment; a window is 4 whole raw files
            n_blk = n_seg // WIN_SEGS
            ok = [True] * n_blk
            t_blk = [starts[b * WIN_SEGS] for b in range(n_blk)]
        else:
            # MARP (GA, SL_01, ...): raw files are longer (e.g. 750 s). Windows are still 300 s
            # of samples (segment = 150000 samples, as review_marks and compare_check_set read
            # them); keep a window only where its raw files follow each other with no gap.
            edge = np.concatenate([[0], np.cumsum(np.round(dur * FS).astype(np.int64))])
            n_blk = int(edge[-1] // (SEG * WIN_SEGS))
            ok, t_blk = [], []
            for b in range(n_blk):
                a0, a1 = b * SEG * WIN_SEGS, (b + 1) * SEG * WIN_SEGS
                i0 = int(np.searchsorted(edge, a0, side="right") - 1)
                i1 = int(np.searchsorted(edge, a1 - 1, side="right") - 1)
                ok.append(all(abs((starts[i + 1] - starts[i]).total_seconds() - dur[i]) < 1 for i in range(i0, i1)))
                t_blk.append(starts[i0] + datetime.timedelta(seconds=(a0 - edge[i0]) / FS))
        count = np.bincount((smp // (SEG * WIN_SEGS)).astype(int), minlength=n_blk + 1)
        for b in range(n_blk):
            s0 = b * WIN_SEGS
            if not ok[b]:
                continue                                              # only whole, gap-free windows
            t = t_blk[b]
            day = t.strftime("%Y-%m-%d")
            if (after and day < after) or (before and day >= before):
                continue
            for kind, lo, hi in KINDS:
                if lo <= count[b] <= hi:
                    blocks[kind].append((site, name, s0 + 1, t, int(count[b])))
    return blocks, dets, files



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--after", default=None)
    ap.add_argument("--before", default=None)
    ap.add_argument("--only", type=int, nargs="+", default=None)   # draw only these kinds (1-4), e.g. --only 1 for silent time
    ap.add_argument("--exclude", nargs="+", default=[])          # leave out folders whose name contains this, e.g. GOM_DT_09_old
    ap.add_argument("--avoid", nargs="+", default=[])            # do not reuse the windows of these sets
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    blocks, dets, files = windows(a.results, a.after, a.before, a.exclude)
    taken = {(r["file"], int(r["start_segment"])) for n in a.avoid
             for r in csv.DictReader(open(os.path.join(HERE, n, "windows.csv")))}
    only = [KINDS[i - 1][0] for i in a.only] if a.only else [k[0] for k in KINDS]
    chosen = []
    per = a.n // len(only)
    for kind in only:
        pool = blocks[kind]
        free = [i for i in rng.permutation(len(pool)) if (pool[i][1], pool[i][2]) not in taken]
        idx = free[:per]
        chosen += [(kind,) + pool[i] for i in idx]
        print("%-24s %6d windows available, %d chosen" % (kind, len(pool), len(idx)))
    chosen.sort(key=lambda c: c[4])

    out = os.path.join(HERE, a.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "windows.csv"), "w", newline="") as fw, open(os.path.join(out, "picks.csv"), "w", newline="") as fp:
        cw, cp = csv.writer(fw), csv.writer(fp)
        cw.writerow(["window", "condition_guess", "site", "file", "start_segment", "start_time", "proposed_shots"])
        cp.writerow(["window", "shot", "time_s"])
        for k, (kind, site, name, seg, t, n) in enumerate(chosen):
            wid = "C%03d" % (k + 1)
            s0 = (seg - 1) * SEG
            ts = (dets[name][(dets[name] >= s0) & (dets[name] < s0 + SEG * WIN_SEGS)] - s0) / FS
            cw.writerow([wid, kind, site, name, seg, t.strftime("%Y-%m-%d %H:%M:%S"), len(ts)])
            cp.writerows([[wid, j + 1, "%.2f" % x] for j, x in enumerate(np.sort(ts))])
    with open(os.path.join(out, "pools.csv"), "w", newline="") as fp:     # windows of each kind in the whole run, to weight the scores
        csv.writer(fp).writerows([["kind", "windows"]] + [[k, len(blocks[k])] for k, _, _ in KINDS])
    for f in ("truth.csv", "review.csv"):                     # start the review from the detector's marks
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    print("%d windows from %d files written to %s" % (len(chosen), len(files), out))
    print("days covered: %s to %s" % (chosen[0][4].strftime("%Y-%m-%d"), chosen[-1][4].strftime("%Y-%m-%d")))
