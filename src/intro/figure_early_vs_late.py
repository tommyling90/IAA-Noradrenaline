# -*- coding: utf-8 -*-
"""
Early vs late training, one figure with five panels (one value per animal and period, paired t test across animals)
  Behaviour : reaction time, hits < 1 s, press similarity of hits < 1 s
  2 photon  : % of neurons activated by the movement (lever press) and % of indicative neurons
Only the raw data folder is read ("data pour projet ai/<group>/<animal>/Spot */D<day>_lever.npy and D<day>_2PHData.npy").
Nothing else is loaded and nothing is written; the figure opens in Python (plt.show()).

Behaviour (cued trials)
  Reaction time    = median over hit/omission of (timePressed - timeTone), s
  Hits < 1 s       = hit/omission with reaction time < 1 s, % of (hit + omission + miss)
  Press similarity = mean pairwise Pearson r of lever trajectories (-0.5 to +1.5 s around the press, minus MVT0)
                     of hits < 1 s, session left out if fewer than MIN_PRESSES presses
Neurons (same logic as 06_stats_prepost.py, p uncorrected)
  trace low pass 1 Hz + Savitzky-Golay 5 frames; per trial mean of the 2 s before vs the 2 s after the event;
  paired t test across trials, p < 0.05 and increase = activated; session skipped if fewer than MIN_TRIALS trials.
  Movement : early presses and unrewarded hits (omission) aligned on the press (MOVEMENT = "all" adds rewarded hits)
  Indicative neurons = respond to the tone only on rewarded hits (name == hit, reward > 0) or only on misses, not on both.
             Responds = paired t test post vs pre (2 s around the tone) across trials, p < 0.05, increase or decrease; both
             classes are brought to the same number of trials by random subsampling (repeated N_REP times, averaged);
             a session needs at least MIN_TRIALS rewarded hits and MIN_TRIALS misses, otherwise it is left out.
Early = first two sessions available (D1, D2; D1, D4 for 1447), Late = D13, D14.
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import butter, filtfilt, savgol_filter

try:
    _ROOT = Path(__file__).resolve().parents[2]          # racine du depot (src/intro/ -> racine)
except NameError:                                        # lance depuis une console
    _ROOT = Path.cwd()
DATA = _ROOT / "data" / "raw"                            # <- change si tes donnees sont ailleurs
_ko = [p.name for p in DATA.iterdir() if p.is_dir() and p.name.startswith("1a")] if DATA.is_dir() else []   # "1a_ko" ou "1a ko"
GROUPS = {"ctrl": "ctrl", "ko": _ko[0] if _ko else "1a_ko"}
COLORS = {"ctrl": "#a8a8a8", "ko": "#6bbcc4"}      # poster style, same colours in every panel (grey / teal)
EARLY_N, LATE_DAYS = 2, (13, 14)
# behaviour
MIN_PRESSES = 5
GRID = np.arange(-0.5, 1.5001, 0.01)
# neurons
MOVEMENT = "no_reward"          # "no_reward" or "all"
PRE_S = POST_S = 2.0
MIN_TRIALS = 10
ALPHA = 0.05
LOWPASS_HZ = 1.0
PRE_REINF = 0.25
N_REP = 5                       # random subsamples for the indicative neurons


def mean_pairwise_r(X):
    X = X[X.std(axis=1) > 0]
    if len(X) < MIN_PRESSES:
        return np.nan
    C = np.corrcoef(X)
    return float(np.mean(C[np.triu_indices(len(X), 1)]))


def session_metrics(lever_file, tm_file):
    lev = np.load(lever_file, allow_pickle=True).item()
    tm = np.load(tm_file, allow_pickle=True).item()["trial_matrix"]
    a = pd.DataFrame({"t": lev["t"], "lever": lev["lever"]}).apply(pd.to_numeric, errors="coerce")
    a = a.dropna().sort_values("t").drop_duplicates("t")
    c = tm[tm["trialType"] == 1]
    hits = c[c["name"].isin(["hit", "omission"])].copy()
    hits["rt"] = hits["timePressed"] - hits["timeTone"]
    n_den = len(hits) + int((c["name"] == "miss").sum())
    fast = hits[hits["rt"] < 1]
    traj = []
    for _, p in fast.iterrows():
        tt = p.timePressed + GRID
        if tt[0] < a.t.iloc[0] or tt[-1] > a.t.iloc[-1]:
            continue
        traj.append(np.interp(tt, a.t.values, a.lever.values) - p.MVT0)
    return dict(rt=hits["rt"].median(),
                hit1=100 * len(fast) / n_den if n_den else np.nan,
                n_fast=len(fast),
                sim1=mean_pairwise_r(np.array(traj)) if len(traj) >= MIN_PRESSES else np.nan)



def event_idx(tm, kind, plane, t_plane_row):
    """index (frame of this plane) of the event of each selected trial"""
    if kind == "movement":
        names = ["early_press", "omission"] + (["hit"] if MOVEMENT == "all" else [])
        sel = tm["name"].isin(names).to_numpy()
        return tm[f"idx_press_{plane}"].to_numpy(dtype=float)[sel], int(sel.sum())
    sel = ((tm["name"] == "hit") & (tm["reward"] > 0)).to_numpy()       # water delivered after a hit
    t = tm["timePressed"].to_numpy(dtype=float)[sel] + PRE_REINF        # reward = press + 0.25 s
    pos = np.searchsorted(t_plane_row, t, side="left").astype(float)
    pos[pos >= len(t_plane_row)] = np.nan
    return pos, int(sel.sum())


def prop_activated(file, kind):
    d = np.load(file, allow_pickle=True).item()
    F, info, tm, tp = d["fluo"].astype(np.float64), d["info_fluo"], d["trial_matrix"], d["t_fluo_plane"]
    fps = 1.0 / np.median(np.diff(tp[0]))
    n_pre, n_post = int(round(PRE_S * fps)), int(round(POST_S * fps))
    b, a = butter(3, LOWPASS_HZ / (fps / 2), btype="low")
    Fs = savgol_filter(filtfilt(b, a, F, axis=1), 5, 2, axis=1)
    planes = info["plane_id"].to_numpy().astype(int)
    shift = int(round(PRE_REINF * fps)) if kind == "reward" else 0
    n_tr = event_idx(tm, kind, 0, tp[0])[1]
    if n_tr < MIN_TRIALS:
        return np.nan, n_tr, len(Fs)
    idx = {p: event_idx(tm, kind, p, tp[p])[0] for p in np.unique(planes)}
    act = 0
    for j in range(len(Fs)):
        pre, post = [], []
        for x in idx[planes[j]]:
            if np.isnan(x):
                continue
            x = int(x)
            xb = x - shift                       # end of the baseline (reward: the moment of the press)
            if xb - n_pre < 0 or x + n_post > Fs.shape[1]:
                continue
            pre.append(Fs[j, xb - n_pre:xb].mean()); post.append(Fs[j, x:x + n_post].mean())
        if len(pre) >= MIN_TRIALS:
            t, p = stats.ttest_rel(post, pre)
            act += (p < ALPHA) and (np.mean(post) > np.mean(pre))
    return 100 * act / len(Fs), n_tr, len(Fs)



def responds(Fj, idx, n_pre, n_post, rng, n_use):
    """True if the neuron changes its activity after the tone, on a random subsample of n_use trials"""
    pre, post = [], []
    for x in idx:
        x = int(x)
        if x - n_pre < 0 or x + n_post > len(Fj):
            continue
        pre.append(Fj[x - n_pre:x].mean()); post.append(Fj[x:x + n_post].mean())
    pre, post = np.array(pre), np.array(post)
    if len(pre) < MIN_TRIALS:
        return np.nan
    k = rng.choice(len(pre), size=min(n_use, len(pre)), replace=False)
    return stats.ttest_rel(post[k], pre[k]).pvalue < ALPHA


def session_indicative(file):
    d = np.load(file, allow_pickle=True).item()
    F, info, tm, tp = d["fluo"].astype(np.float64), d["info_fluo"], d["trial_matrix"], d["t_fluo_plane"]
    fps = 1.0 / np.median(np.diff(tp[0]))
    n_pre, n_post = int(round(PRE_S * fps)), int(round(POST_S * fps))
    b, a = butter(3, LOWPASS_HZ / (fps / 2), btype="low")
    Fs = savgol_filter(filtfilt(b, a, F, axis=1), 5, 2, axis=1)
    planes = info["plane_id"].to_numpy().astype(int)
    c = tm["trialType"] == 1
    sel_hit = (c & (tm["name"] == "hit") & (tm["reward"] > 0)).to_numpy()      # rewarded hits only (no omission)
    sel_miss = (c & (tm["name"] == "miss")).to_numpy()
    n_hit, n_miss = int(sel_hit.sum()), int(sel_miss.sum())
    out = dict(n_hit=n_hit, n_miss=n_miss, n_neurons=len(Fs), hit_only=np.nan, miss_only=np.nan, both=np.nan)
    if min(n_hit, n_miss) < MIN_TRIALS:
        return out
    n_use = min(n_hit, n_miss)
    idx = {p: (tm[f"idx_tone_{p}"].to_numpy(dtype=float)[sel_hit], tm[f"idx_tone_{p}"].to_numpy(dtype=float)[sel_miss])
           for p in np.unique(planes)}
    rng = np.random.default_rng(0)
    res = np.zeros((N_REP, 3))
    for rep in range(N_REP):
        h_only = m_only = both = 0
        for j in range(len(Fs)):
            ih, im = idx[planes[j]]
            rh = responds(Fs[j], ih[~np.isnan(ih)], n_pre, n_post, rng, n_use)
            rm = responds(Fs[j], im[~np.isnan(im)], n_pre, n_post, rng, n_use)
            if np.isnan(rh) or np.isnan(rm):
                continue
            h_only += bool(rh and not rm); m_only += bool(rm and not rh); both += bool(rh and rm)
        res[rep] = 100 * np.array([h_only, m_only, both]) / len(Fs)
    out.update(hit_only=res[:, 0].mean(), miss_only=res[:, 1].mean(), both=res[:, 2].mean())
    return out



# ---------------------------------------------------------------- load every session
rows = []
for label, folder in GROUPS.items():
    for adir in sorted(p for p in (DATA / folder).iterdir() if p.is_dir() and not p.name.startswith(".")):
        for lf in sorted(adir.glob("Spot */D*_lever.npy")):
            day = int(re.match(r"D(\d+)_lever", lf.name).group(1))
            tf = lf.with_name(f"D{day}_2PHData.npy")
            if not tf.exists():
                continue
            r = dict(group=label, animal=adir.name, day=day, **session_metrics(lf, tf))
            r["movement"], r["n_movement"], r["n_neurons"] = prop_activated(tf, "movement")
            ind = session_indicative(tf)                          # rewarded hit vs miss, aligned on the tone
            r["indicative"] = ind["hit_only"] + ind["miss_only"]
            rows.append(r)
S = pd.DataFrame(rows).sort_values(["group", "animal", "day"]).reset_index(drop=True)

MEAS = [("rt", "Reaction time (s)"),
        ("hit1", "Hits < 1 s (%)"),
        ("sim1", "Press similarity (r)"),
        ("movement", "Activated by movement (%)"),
        ("indicative", "Indicative neurons (%)")]
per = []
for (g, an), d in S.groupby(["group", "animal"]):
    early = d[d.day < LATE_DAYS[0]].head(EARLY_N); late = d[d.day.isin(LATE_DAYS)]
    r = dict(group=g, animal=an)
    for k, _ in MEAS:
        r[k + "_early"] = early[k].mean(); r[k + "_late"] = late[k].mean()
    per.append(r)
P = pd.DataFrame(per)

# ---------------------------------------------------------------- figure (poster style)
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 12,
                     "axes.labelsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 11,
                     "axes.linewidth": 1.3, "xtick.major.width": 1.3, "ytick.major.width": 1.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.2), constrained_layout=True)
res = []
for ax, (k, ylab) in zip(axes, MEAS):
    d = P.dropna(subset=[k + "_early", k + "_late"])
    for _, r in d.iterrows():
        ax.plot([0, 1], [r[k + "_early"], r[k + "_late"]], "-o", color=COLORS[r.group], lw=1.6, ms=4.5, zorder=2)
    e, l = d[k + "_early"].values, d[k + "_late"].values
    ax.errorbar([0, 1], [e.mean(), l.mean()], yerr=[stats.sem(e), stats.sem(l)], color="k", lw=1.6,
                marker="s", ms=7, capsize=4, capthick=1.6, zorder=5)
    t = stats.ttest_rel(l, e)
    res.append(dict(measure=k, n=len(d), early=e.mean(), late=l.mean(), t=t.statistic, p=t.pvalue))
    ptxt = f"{t.pvalue:.3f}" if t.pvalue < 0.01 else f"{t.pvalue:.2f}"
    ax.set_title(f"p = {ptxt}" + (" *" if t.pvalue < 0.05 else ""), fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Naive", "Expert"]); ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(ylab); ax.margins(y=0.1)
ax = axes[0]                                    # legend in the first panel, on the left
lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.4 * (hi - lo))   # room above the data for the legend
for g in COLORS:
    ax.plot([], [], "-o", color=COLORS[g], lw=1.6, label=g)
ax.plot([], [], "-s", color="k", lw=1.6, label="mean \u00b1 SEM")
ax.legend(frameon=False, fontsize=11, loc="upper left", handlelength=1.2, labelspacing=0.2, borderaxespad=0.1)
print(P.round(2).to_string(index=False)); print(pd.DataFrame(res).round(3).to_string(index=False))
plt.show()
