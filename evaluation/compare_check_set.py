"""Score a detector against reviewed check sets: precision and recall per site.

    python compare_check_set.py check_GC_all check_GC_all_silent [...] [--csv supplement_precision_recall.csv]

Each set was made by make_check_set.py and reviewed with review_marks. The
detector's marks (picks.csv) are compared with the reviewed shots (truth.csv):
a shot is found when a mark lies within 2 s of it (as score_detector.m).
Windows marked "dropped", "airguns unclear" or "unknown", or not reviewed yet, are left out.

Windows were drawn in four kinds by the detector's own count (none, 1-10,
11-30, >30 detections), so a plain total over-weights busy windows. When a
set has pools.csv (the number of windows of each kind in the whole run), each
kind is weighted by how common it is, giving estimates for the whole run.
Sets of the same site are pooled. Sets with the same pools.csv come from the
same run and share its weights; a top-up set drawn from other deployments of
the site (e.g. check_SL_top: SL_01/02, run later) has its own pools.csv, and
its kinds are weighted as their own strata, so the site estimate covers both runs.

Reported per site:
    precision  share of the detector's marks that are real shots
    recall     share of real shots the detector marked
    windows    share of windows with airguns that got at least one mark
--curve fig.png reruns the network on the reviewed windows (scores cached in
<set>/scores/, made exactly as run_network.py makes them) and draws precision
against recall over thresholds 0.05-0.95 for each site, weighted the same way,
with the threshold in use marked; the values go to fig.csv.
--xcorr adds the original (xcorr) detector over its settings, from the
detections written by xcorr_check_sets.m, scored as score_detector.m does.
--minutes adds the network scored by minute: a minute with a reviewed shot is an
airgun minute, and it is detected when it holds a mark (as airgun minutes are counted).
95% intervals come from resampling windows within each kind. For the
silent kind, the share of silent windows that hold airguns is also given
with an exact upper bound, since a handful of clean windows cannot rule it out.
"""
import argparse
import collections
import csv
import os
import re

import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 2.0
LEAVE_OUT = ("dropped", "airguns unclear", "unknown", "not reviewed")
SILENT = "no detections"


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def score_window(p, t):
    """Shots found, shots missed, marks with no shot."""
    used, hit = set(), 0
    for x in t:
        c = [i for i, y in enumerate(p) if i not in used and abs(y - x) <= TOL]
        if c:
            used.add(min(c, key=lambda i: abs(p[i] - x)))
            hit += 1
    return hit, len(t) - hit, len(p) - len(used)


def load(name):
    d = os.path.join(HERE, name)
    rev = {r["window"]: r["status"] for r in read(os.path.join(d, "review.csv"))}
    P, T = collections.defaultdict(list), collections.defaultdict(list)
    for r in read(os.path.join(d, "picks.csv")):
        P[r["window"]].append(float(r["time_s"]))
    for r in read(os.path.join(d, "truth.csv")):
        T[r["window"]].append(float(r["time_s"]))
    pools = {r["kind"]: int(r["windows"]) for r in read(os.path.join(d, "pools.csv"))}
    rows, out = [], 0
    for w in read(os.path.join(d, "windows.csv")):
        st = rev.get(w["window"])
        if st is None or st in LEAVE_OUT:
            out += 1
            continue
        p, t = sorted(P[w["window"]]), (sorted(T[w["window"]]) if st.startswith("airguns") else [])
        hit, miss, false = score_window(p, t)
        rows.append(dict(set=name, window=w["window"], kind=w["condition_guess"], marks=len(p), shots=len(t),
                         year=int(w["start_time"][:4]),
                         hit=hit, miss=miss, false=false, truth=t, picks=p, site_folder=w["site"], file=w["file"],
                         seg=int(w["start_segment"])))
    site = re.search(r"(?:GofMX_|^)([A-Z]+)", rows[0]["set"].replace("check_", "")).group(1) if rows else name
    return site, rows, pools, out


def estimate(rows, pools):
    """Weighted precision, recall, window recall."""
    kinds = collections.defaultdict(list)
    for r in rows:
        kinds[r["stratum"]].append(r)
    if rows and all("w" in r for r in rows):     # --years: weights fixed from the whole sample (domain estimate)
        s = lambda f: sum(r["w"] * f(r) for r in rows)
    else:
        w = {k: (pools.get(k, len(v)) / len(v)) if pools else 1.0 for k, v in kinds.items()}
        s = lambda f: sum(w[k] * sum(f(r) for r in v) for k, v in kinds.items())
    marks, shots = s(lambda r: r["marks"]), s(lambda r: r["shots"])
    aw = s(lambda r: r["shots"] > 0)
    return ((marks - s(lambda r: r["false"])) / marks if marks else np.nan,
            s(lambda r: r["hit"]) / shots if shots else np.nan,
            s(lambda r: r["shots"] > 0 and r["marks"] > 0) / aw if aw else np.nan)


def boot(rows, pools, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    kinds = collections.defaultdict(list)
    for r in rows:
        kinds[r["stratum"]].append(r)
    est = []
    for _ in range(n):
        rs = [v[i] for v in kinds.values() for i in rng.integers(0, len(v), len(v))]
        est.append(estimate(rs, pools))
    return np.nanpercentile(np.array(est, dtype=float), [2.5, 97.5], axis=0)



# ---- precision-recall curve: the network's scores on the reviewed windows ----
ROOTS = ["//frosty.ucsd.edu/GofMX_Decimated_%s" % k for k in ("8", "10", "12", "11", "9", "7", "6_BU", "2", "1")] + \
        ["//snowman.ucsd.edu/GofMX_Decimated_%s" % k for k in ("5", "4", "3")]
NCOL, XCOL, MCOL = "#2a6fbb", "#e07b39", "#2a9d6f"     # network (shots), original detector, network (minutes)
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def xwav_path(site, file):
    """As find_xwav.m: the df100 xwav of a window (df10 for the MARP deployments that have no df100)."""
    import glob
    folder = site if site.startswith("GofMX_") else "GOM_" + site
    for root in ROOTS:
        p = glob.glob(os.path.join(root, folder, "*_df100", file))
        if p:
            return p[0]
    stem = file[:-len(".x.wav")]
    for root in ROOTS:
        p = sorted(glob.glob(os.path.join(root, folder, "*df100*", glob.escape(stem) + "*.x.wav")))   # not the df20 copy
        if p:
            return p[0]
    for root in ROOTS:
        for sub in ("*_df10", os.path.join("*_df10", "*_df10")):    # CC_01 has one more folder level
            p = sorted(glob.glob(os.path.join(root, folder, sub, file)))
            if p:
                return p[0]
    raise FileNotFoundError(file)


def window_probability(path, s0, models, pad_s=5.0):
    """Network scores of a window, made exactly as run_network.py makes them for the whole
    deployment (same 300 s pieces on the same grid, same edges). A window can span several
    stretches of continuous recording; each is scored on its own, as in the run.
    Returns a list of (times from window start, scores), one per stretch."""
    import soundfile as sf
    import torch
    import data
    import run_network as rn
    fs, _, raws = rn.read_xwav_header(path)
    s1 = s0 + 4 * data.SEG
    pad = int(pad_s / data.HOP_S)
    out = []
    with sf.SoundFile(path) as snd:
        for _, first, n in rn.continuous_runs(raws, fs):
            if first >= s1 or first + n <= s0 or n < rn.MIN_RUN_S * fs:
                continue
            n = (n // rn.HOP) * rn.HOP
            loc = s0 - first                                 # window start within the stretch (may be < 0)
            lo = max(0, loc // rn.HOP - pad)
            hi = min(n // rn.HOP + 1, (loc + 4 * data.SEG) // rn.HOP + pad)
            starts = [0] if n <= rn.PIECE else list(range(0, n - rn.PIECE, rn.STEP)) + [n - rn.PIECE]
            pieces = []
            for k, p0 in enumerate(starts):                  # the same pieces and kept parts as run_probability
                o0 = p0 // rn.HOP
                o1 = o0 + min(rn.PIECE, n) // rn.HOP + 1
                a = 0 if k == 0 else pieces[-1][2]
                b = o1 if k == len(starts) - 1 else o1 - rn.MARGIN
                pieces.append((p0, a, b))
            prob = np.zeros(hi - lo, dtype=np.float32)
            for p0, a, b in pieces:
                if b <= lo or a >= hi:
                    continue
                snd.seek(first + p0)
                y = snd.read(min(rn.PIECE, n), dtype="int16", always_2d=True)[:, 0].astype(np.float32)
                with torch.no_grad():
                    x = torch.from_numpy(data.spectrogram(y)[None])
                    pk = torch.stack([torch.sigmoid(m(x)) for m in models]).mean(0)[0].numpy()
                o0 = p0 // rn.HOP
                a2, b2 = max(a, lo), min(b, hi)
                prob[a2 - lo:b2 - lo] = pk[a2 - o0:b2 - o0]
            out.append(((np.arange(lo, hi) * rn.HOP - loc) / fs, prob))
    return out


def add_scores(rows, models):
    """Network scores of each window, cached in <set>/scores/<window>.npz."""
    for i, r in enumerate(rows):
        f = os.path.join(HERE, r["set"], "scores", r["window"] + ".npz")
        if not os.path.exists(f):
            os.makedirs(os.path.dirname(f), exist_ok=True)
            parts = window_probability(xwav_path(r["site_folder"], r["file"]), (r["seg"] - 1) * 150000, models)
            np.savez(f, **{"t%d" % k: t for k, (t, _) in enumerate(parts)}, **{"p%d" % k: q for k, (_, q) in enumerate(parts)})
            print("  scores %s %s (%d of %d)" % (r["set"], r["window"], i + 1, len(rows)), flush=True)
        z = np.load(f)
        r["parts"] = [(z["t%d" % k], z["p%d" % k]) for k in range(len(z.files) // 2)]


def at_threshold(rows, thr):
    """The rows rescored with the detections the network makes at this threshold."""
    import score
    out = []
    for r in rows:
        d = np.concatenate([score.pick(q, thr)[:, 0] + t[0] for t, q in r["parts"]] or [np.zeros(0)])
        d = np.sort(d[(d >= 0) & (d < 300)])
        hit, miss, false = score_window(list(d), r["truth"])
        out.append(dict(r, marks=len(d), hit=hit, miss=miss, false=false, picks=list(d)))
    return out


def as_minutes(rows):
    """The rows scored by minute instead of by shot: each window is five minutes; a minute is an
    airgun minute when it holds a reviewed shot and is detected when it holds a mark (as the
    airgun-minute counts are made)."""
    out = []
    for r in rows:
        t = {int(x // 60) for x in r["truth"] if 0 <= x < 300}
        p = {int(x // 60) for x in r["picks"] if 0 <= x < 300}
        out.append(dict(r, marks=len(p), shots=len(t), hit=len(t & p), miss=len(t - p), false=len(p - t)))
    return out


SNR_EDGES = [-np.inf, 6, 10, 15, 20, np.inf]          # dB bins for --strength


def shot_snr(r):
    """Strength of each reviewed shot of a window: 10-250 Hz band, 0.5 s RMS; signal = loudest 0.5 s
    from 0.5 s before to 1.5 s after the mark; background = 20th percentile of the 0.5 s RMS over
    the 30 s around it (between pulses). SNR in dB. Cached in <set>/snr/<window>.npz."""
    f = os.path.join(HERE, r["set"], "snr", r["window"] + ".npz")
    if os.path.exists(f):
        return np.load(f)["snr"]
    import scipy.signal
    import soundfile as sf
    fs = 2000
    with sf.SoundFile(xwav_path(r["site_folder"], r["file"])) as snd:
        snd.seek((r["seg"] - 1) * 150000)
        x = snd.read(600000, dtype="float32", always_2d=True)[:, 0]
    y = scipy.signal.sosfiltfilt(scipy.signal.butter(4, [10, 250], "bandpass", fs=fs, output="sos"), x - x.mean())
    hop = fs // 10
    rms = np.sqrt(np.convolve(y ** 2, np.ones(fs // 2) / (fs // 2), "same"))[::hop]   # 0.5 s RMS every 0.1 s
    snr = []
    for t in r["truth"]:
        i = int(round(t * 10))
        sig = rms[max(0, i - 5):i + 16].max() if i - 5 < len(rms) else np.nan
        bg = np.percentile(rms[max(0, i - 150):i + 150], 20)
        snr.append(20 * np.log10(sig / bg) if bg > 0 else np.nan)
    snr = np.array(snr)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, snr=snr)
    return snr


def shot_found(p, t):
    """For each reviewed shot, whether a mark matched it (as score_window)."""
    used, out = set(), []
    for x in t:
        c = [i for i, y in enumerate(p) if i not in used and abs(y - x) <= TOL]
        if c:
            used.add(min(c, key=lambda i: abs(p[i] - x)))
        out.append(bool(c))
    return np.array(out)


def score_intervals(det, t):
    """As score_detector.m: a shot is found by the first unused detection whose span (plus 2 s) holds it."""
    used = [False] * len(det)
    hit = 0
    for x in t:
        for i, (a, b) in enumerate(det):
            if not used[i] and a - TOL <= x <= b + TOL:
                used[i] = True
                hit += 1
                break
    return hit, len(t) - hit, used.count(False)


def xcorr_curve(rows, pools):
    """Weighted precision, recall, window recall of the original detector at each setting run by
    xcorr_check_sets.m; None when a set has not been run at every setting."""
    sets = sorted({r["set"] for r in rows})
    sp = os.path.join(HERE, sets[0], "xcorr_settings.csv")
    if not os.path.exists(sp):
        return None
    settings = read(sp)
    c = []
    for st in settings:
        det = collections.defaultdict(list)
        for name in sets:
            f = os.path.join(HERE, name, "detections_xcorr_%s.csv" % st["setting"])
            if not os.path.exists(f):
                return None
            for d in read(f):
                det[(name, d["window"])].append((float(d["start_s"]), float(d["end_s"])))
        rs = []
        for r in rows:
            dd = sorted(det[(r["set"], r["window"])])
            hit, miss, false = score_intervals(dd, r["truth"])
            rs.append(dict(r, marks=len(dd), hit=hit, miss=miss, false=false))
        c.append((int(st["in_use"]),) + estimate(rs, pools))
    return np.array(c, dtype=float)


def plot_curves(curves, used, path, xcurves=None, mcurves=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(curves)
    nc = int(np.ceil(np.sqrt(n)))
    nr = -(-n // nc)
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.6 * nr + 0.4), sharex=True, sharey=True, squeeze=False)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    lo = min(100 * np.nanmin(c[:, 1:3]) for c in curves.values())
    lim = (max(0, np.floor(lo / 10) * 10 - 2), 101)
    for ax, (site, c) in zip(axs.flat, curves.items()):
        k = int(np.argmin(np.abs(c[:, 0] - used)))
        txt = "CNN: P %.1f%%, R %.1f%%" % (100 * c[k, 1], 100 * c[k, 2])
        x = (xcurves or {}).get(site)
        if x is not None:
            ax.plot(100 * x[:, 2], 100 * x[:, 1], color=XCOL, lw=2, label="Cross-correlation")
            j = int(np.argmax(x[:, 0]))
            ax.plot(100 * x[j, 2], 100 * x[j, 1], "o", ms=7, color=XCOL, mec="white", mew=1.5, zorder=3)
            txt += "\nCross-corr.: P %.1f%%, R %.1f%%" % (100 * x[j, 1], 100 * x[j, 2])
        m = (mcurves or {}).get(site)
        if m is not None:
            txt = "Shots: P %.1f%%, R %.1f%%\nMinutes: P %.1f%%, R %.1f%%" % (100 * c[k, 1], 100 * c[k, 2], 100 * m[k, 1], 100 * m[k, 2])
            ax.plot(100 * m[:, 2], 100 * m[:, 1], color=MCOL, lw=2, label="Airgun minutes")
            ax.plot(100 * m[k, 2], 100 * m[k, 1], "o", ms=7, color=MCOL, mec="white", mew=1.5, zorder=4)
        ax.plot(100 * c[:, 2], 100 * c[:, 1], color=NCOL, lw=2, label="Shots" if m is not None else "CNN")
        ax.plot(100 * c[k, 2], 100 * c[k, 1], "o", ms=7, color=NCOL, mec="white", mew=1.5, zorder=4)
        ax.set_title(site, fontsize=10)
        ax.text(0.04, 0.04, txt, transform=ax.transAxes, fontsize=7, color="#333333", va="bottom", ha="left", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        ax.grid(color="#e5e5e5", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
    for ax in axs[-1]:
        ax.set_xlabel("Recall (%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Precision (%)")
    if mcurves:
        fig.suptitle("CNN precision vs recall, thresholds 0.05-0.95, by shot and by airgun minute\n(dot and values: threshold in use, %.2f)" % used, fontsize=9)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h[::-1], l[::-1], loc="upper right", fontsize=8, frameon=False)
    elif xcurves:
        fig.suptitle("Precision vs recall over each detector's settings\n(dot and values: settings in use; CNN threshold %.2f)" % used, fontsize=9)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h[::-1], l[::-1], loc="upper right", fontsize=8, frameon=False)
    else:
        fig.suptitle("Precision vs recall, thresholds 0.05-0.95\n(dot and values: threshold used, %.2f)" % used, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print("curves drawn to", path)


ap = argparse.ArgumentParser()
ap.add_argument("sets", nargs="+")
ap.add_argument("--csv", default=None)   # also write the table here, e.g. for the supplement
ap.add_argument("--curve", default=None)  # also draw precision-recall curves to this .png (values to the .csv beside it)
ap.add_argument("--model", default="network_airgun")
ap.add_argument("--xcorr", action="store_true")   # add the original detector's curve (run xcorr_check_sets.m first)
ap.add_argument("--minutes", action="store_true")  # add the network's curve scored by airgun minute
ap.add_argument("--strength", action="store_true")  # recall by shot strength (SNR bins), weighted as the table
ap.add_argument("--years", type=int, nargs=2, metavar=("FIRST", "LAST"), default=None)
# --years: score only windows from these years (e.g. 2010 2015 vs 2016 2026, to compare eras). Each window
# keeps the weight it has in the whole sample (pools / windows drawn of its kind), so the estimate is for
# that period of the run; intervals resample the period's windows within each kind.
a = ap.parse_args()

by_site = collections.defaultdict(lambda: dict(rows=[], pools={}, runs=[], sets=[], out=0))
for name in a.sets:
    site, rows, pools, out = load(name)
    g = by_site[site]
    if pools not in g["runs"]:                  # a new run (e.g. a top-up set): its kinds are separate strata
        g["runs"].append(pools)
    run = g["runs"].index(pools)
    for r in rows:
        r["stratum"] = (run, r["kind"])
    g["pools"].update({(run, k): n for k, n in pools.items()})
    g["rows"] += rows
    g["sets"].append(name)
    g["out"] += out
if a.years:
    for site, g in list(by_site.items()):
        n = collections.Counter(r["stratum"] for r in g["rows"])
        for r in g["rows"]:
            r["w"] = g["pools"].get(r["stratum"], n[r["stratum"]]) / n[r["stratum"]] if g["pools"] else 1.0
        g["rows"] = [r for r in g["rows"] if a.years[0] <= r["year"] <= a.years[1]]
        if not g["rows"]:
            del by_site[site]
    print("windows from %d to %d only" % tuple(a.years))

table = []
print("%-5s %8s  %-22s %-22s %-22s %s" % ("site", "windows", "precision", "recall (shots)", "recall (windows)", "silent windows with airguns"))
for site, g in by_site.items():
    rows, pools = g["rows"], g["pools"]
    est, ci = estimate(rows, pools), boot(rows, pools)
    sil = [r for r in rows if r["kind"] == SILENT]
    k = sum(r["shots"] > 0 for r in sil)
    up = beta.ppf(0.975, k + 1, len(sil) - k) if sil else np.nan
    cell = lambda i: "%5.1f%% (%4.1f-%5.1f)" % (100 * est[i], 100 * ci[0, i], 100 * ci[1, i])
    print("%-5s %8d  %-22s %-22s %-22s %d of %d (up to %.0f%%)" % (site, len(rows), cell(0), cell(1), cell(2), k, len(sil), 100 * up))
    table.append(dict(site=site, windows=len(rows), left_out=g["out"], shots=sum(r["shots"] for r in rows),
                      marks=sum(r["marks"] for r in rows),
                      precision=round(100 * est[0], 1), precision_lo=round(100 * ci[0, 0], 1), precision_hi=round(100 * ci[1, 0], 1),
                      recall=round(100 * est[1], 1), recall_lo=round(100 * ci[0, 1], 1), recall_hi=round(100 * ci[1, 1], 1),
                      window_recall=round(100 * est[2], 1), silent_windows=len(sil), silent_with_airguns=k,
                      silent_upper95=round(100 * up, 1), weighted=bool(pools), sets=" ".join(g["sets"])))
    if a.strength:                              # recall by shot strength: each shot weighted as its window
        n = collections.Counter(r["stratum"] for r in rows)
        ww, ss, ff = [], [], []
        for r in rows:
            if not r["truth"]:
                continue
            wr = r.get("w", (pools.get(r["stratum"], n[r["stratum"]]) / n[r["stratum"]]) if pools else 1.0)
            ss.append(shot_snr(r)); ff.append(shot_found(r["picks"], r["truth"])); ww.append(np.full(len(r["truth"]), wr))
        ss, ff, ww = np.concatenate(ss), np.concatenate(ff), np.concatenate(ww)
        cells = []
        for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:]):
            m = (ss >= lo) & (ss < hi)
            cells.append("%s: %s (%d)" % ("<%g" % hi if lo == -np.inf else ">=%g" % lo if hi == np.inf else "%g-%g" % (lo, hi),
                                           "%5.1f%%" % (100 * np.sum(ww[m] * ff[m]) / np.sum(ww[m])) if m.any() else "   - ", m.sum()))
        print("      recall by shot SNR (dB): " + "; ".join(cells) + "; median SNR %.1f dB" % np.nanmedian(ss))
    if a.minutes:                               # the same windows scored by airgun minute (deployment run's marks)
        mrows = as_minutes(rows)
        me, mci = estimate(mrows, pools), boot(mrows, pools)
        print("      by minute: precision %5.1f%% (%4.1f-%5.1f), recall %5.1f%% (%4.1f-%5.1f); %d airgun minutes" % (
            100 * me[0], 100 * mci[0, 0], 100 * mci[1, 0], 100 * me[1], 100 * mci[0, 1], 100 * mci[1, 1],
            sum(r["shots"] for r in mrows)))
    note = "weighted by pools.csv" if pools else "NOT weighted (no pools.csv): busy windows are over-represented"
    print("      %s; %d windows left out (dropped/unclear); sets: %s" % (note, g["out"], ", ".join(g["sets"])))
if a.csv:
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("table written to", a.csv)

if a.curve:
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cnn"))
    import ensemble
    models, thrs = ensemble.load(a.model)
    used = ensemble.threshold_of(thrs)
    curves, out, xcurves, mcurves = {}, [], {}, {}
    for site, g in by_site.items():
        add_scores(g["rows"], models)
        same = sum(len(x["picks"]) == len(r["picks"]) and np.allclose(sorted(x["picks"]), sorted(r["picks"]), atol=0.25)
                   for x, r in zip(at_threshold(g["rows"], used), g["rows"]))
        print("%s: at %.2f the rescored windows give the deployment run's marks in %d of %d windows"
              % (site, used, same, len(g["rows"])))
        c = []
        for thr in THRESHOLDS:
            pr, rc, wr = estimate(at_threshold(g["rows"], thr), g["pools"])
            c.append((thr, pr, rc, wr))
            out.append(dict(site=site, threshold=thr, precision=round(100 * pr, 2), recall=round(100 * rc, 2),
                            window_recall=round(100 * wr, 2)))
        curves[site] = np.array(c, dtype=float)
        if a.minutes:
            c = []
            for thr in THRESHOLDS:
                pr, rc, wr = estimate(as_minutes(at_threshold(g["rows"], thr)), g["pools"])
                c.append((thr, pr, rc, wr))
                out.append(dict(site=site, threshold="%.2f minutes" % thr, precision=round(100 * pr, 2), recall=round(100 * rc, 2),
                                window_recall=round(100 * wr, 2)))
            mcurves[site] = np.array(c, dtype=float)
        if a.xcorr:
            x = xcorr_curve(g["rows"], g["pools"])
            if x is None:
                print("%s: the original detector has not been run on every setting (xcorr_check_sets.m); left off" % site)
            else:
                xcurves[site] = x
                for row in x:
                    out.append(dict(site=site, threshold="cross-correlation" + (" in use" if row[0] else ""), precision=round(100 * row[1], 2),
                                    recall=round(100 * row[2], 2), window_recall=round(100 * row[3], 2)))
    with open(os.path.splitext(a.curve)[0] + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    plot_curves(curves, used, a.curve, xcurves, mcurves)
