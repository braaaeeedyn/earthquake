"""Data-leakage audit of the Detect and Size training process.

Read-only: it trains only throwaway probes and never touches a checkpoint. Each section prints
PASS / WARN / FAIL / INFO lines and merges its results into data/processed/leakage_audit.json.

  splits     split integrity: every window in exactly one split, chronological order and gaps, quakes or
             noise times cut by a boundary, same-station waveform overlap across splits, byte-identical
             windows, duplicate catalog events, aftershock sequences spanning a boundary, checkpoint
             lineage, and which periods every replay day list and fitted artifact touched
  neardup    detection: waveform correlation (+-0.5 s lag) of every val/test window with every TRAIN
             window at the same station; detector AUC with vs without a near-duplicate in train; the
             checkpoint threshold recomputed on validation
  magnitude  normalizers and quick-check coefficients refit on train only and compared with the shipped
             ones; ensemble vs amp+dist baseline error by distance to the nearest TRAIN epicentre
             (memorization = a deep-model edge that grows near training quakes); catalog-derived inputs
             removed (picked rows only, 10 km location error)
  shortcut   detection: can anything other than the quake separate the classes? The production detector
             on 20 s of PRE-P noise of event windows vs noise windows; a spectral + float16-storage
             feature probe; a station + hour metadata probe; within-station AUC
  probe      (GPU training) the detector architecture trained to tell pre-P noise from noise windows
  shuffle    (GPU training) label-permutation retrains of both models, each with a true-label control

  python scripts/leakage_audit.py splits|neardup|magnitude|shortcut|probe|shuffle|all
Low RAM: data is loaded in chunks; run `probe` and `shuffle` detached (CLAUDE.md long-jobs note).
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from scipy.signal import butter, sosfilt  # noqa: E402
from scipy.stats import kurtosis  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import demo_detect as dd  # noqa: E402
import demo_magnitude as dm  # noqa: E402
from eq import locate, network, stats  # noqa: E402
from eq.catalog import load_catalog  # noqa: E402
from eq.models import DetectorNet, adjacency, sta_lta_scores  # noqa: E402
from eq.pipeline import SR, Config, det_prep  # noqa: E402

OUT = ROOT / "data" / "processed" / "leakage_audit.json"
V2 = ROOT / "data" / "processed" / "v2"
SPL = ("tr", "va", "te")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEG = 2000                                       # 20 s segments: pre-P = P-26 .. P-6 s
EDGES = (1, 2, 4, 8, 12, 18, 25, 35, 50.1)       # probe bands (Hz); the common low-pass is 18 Hz
REPORT = {}


def rec(name, level, msg, **data):
    print(f"  [{level}] {name}: {msg}", flush=True)
    REPORT[name] = {"level": level, "msg": msg, **data}


def save(section):
    rep = json.loads(OUT.read_text()) if OUT.exists() else {}
    rep[section] = dict(REPORT)
    REPORT.clear()
    OUT.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def iso(t):
    return pd.to_datetime(float(t), unit="s").strftime("%Y-%m-%d %H:%M")


def labels(n, parts):
    """Split label per row, and how many splits claim each row (must be exactly 1)."""
    lab, cnt = np.full(n, "", "U2"), np.zeros(n, int)
    for k, idx in parts.items():
        lab[idx] = k
        np.add.at(cnt, idx, 1)
    return lab, cnt


def det():
    """demo_detect.load() (the training code's own split) plus per-window metadata and split labels."""
    d, pos, noise, hard, sp, hs, p = dd.load()
    D = SimpleNamespace(d=d, pos=pos, noise=noise, hard=hard, sp=sp, hs=hs, p=p,
                        pos_t=d["pos_time"], pos_sta=d["pos_sta"], pos_dist=d["pos_dist"],
                        noise_t=d["noise_time"], noise_sta=d["noise_sta"],
                        hard_t=d["hard_time"], hard_sta=d["hard_sta"].astype(str))
    D.pl, D.pc = labels(len(pos), {k: sp[k][0] for k in SPL})
    D.nl, D.nc = labels(len(noise), {k: sp[k][1] for k in SPL})
    D.hl, D.hc = labels(len(hard), hs)
    D.p_abs = D.pos_t + locate.travel_time(D.pos_dist, locate.DEPTH_KM, corrected=False)   # +-6 s pick search
    return D


def catalog():
    c = load_catalog("2000-01-01", "2026-10-05", min_mag=1.0)
    return c.time.values.astype("datetime64[ms]").astype(np.int64) / 1e3, c.lat.values, c.lon.values, c.mag.values


def chunked_prep(arr, idx, starts, n=dd.NPTS):
    """det_prep'd (len(idx), n) windows arr[i, s:s+n], 2048 at a time (low RAM)."""
    starts = np.broadcast_to(starts, len(idx))
    out = np.empty((len(idx), n), np.float32)
    for a in range(0, len(idx), 2048):
        out[a:a + 2048] = det_prep(np.stack([arr[i, s:s + n] for i, s in zip(idx[a:a + 2048], starts[a:a + 2048])]))
    return out


def overlap_pairs(sta, t0, t1):
    """(i, j) pairs of windows at the same station whose [t0, t1) spans overlap."""
    pairs = []
    for s in np.unique(sta):
        i = np.flatnonzero(sta == s)
        i = i[np.argsort(t0[i], kind="stable")]
        for a in range(len(i)):
            b = a + 1
            while b < len(i) and t0[i[b]] < t1[i[a]]:
                pairs.append((i[a], i[b]))
                b += 1
    return np.array(pairs, int).reshape(-1, 2)


def pair_kinds(lab, pairs):
    """Counter of 'a-b' split pairs for pairs whose two windows sit in different splits."""
    li, lj = lab[pairs[:, 0]], lab[pairs[:, 1]]
    return Counter("-".join(sorted(x)) for x in zip(li[li != lj], lj[li != lj]))


def seq_links(t, lat, lon, lab, days=30, km=50):
    """Later-split quakes with an earlier-split quake <= `km` away in the `days` before them (same sequence)."""
    o = np.argsort(t)
    t, lat, lon, lab = t[o], lat[o], lon[o], lab[o]
    rank = np.array([SPL.index(x) for x in lab])                  # tr=0, va=1, te=2
    n = Counter()
    for j in np.flatnonzero(rank > 0):
        c = np.arange(np.searchsorted(t, t[j] - days * 86400), j)
        c = c[rank[c] < rank[j]]
        near = locate.haversine_km(lat[j], lon[j], lat[c], lon[c]) <= km
        for r in np.unique(rank[c][near]):
            n[f"{SPL[r]}->{lab[j]}"] += 1
    return dict(n)


# ================================================================= splits

def sec_splits():
    assert overlap_pairs(np.array([0, 0, 0, 1]), np.array([0., 5, 100, 0]), np.array([10., 15, 110, 10])).tolist() == [[0, 1]]
    D = det()
    mz = np.load(dm.NPZ)
    et, elat, elon, edep = mz["ev_time"], mz["ev_lat"], mz["ev_lon"], mz["ev_depth"]
    row_ev, row_sta, row_dist, row_ok = mz["row_ev"], mz["row_sta"], mz["row_dist"], mz["row_pick_ok"]
    ml, mc = labels(len(et), dict(zip(SPL, dm.split_chrono(et))))

    bad = {k: int((c != 1).sum()) for k, c in (("det_pos", D.pc), ("det_noise", D.nc), ("hard_neg", D.hc),
                                                 ("mag_events", mc))}
    rec("disjoint_complete", "FAIL" if any(bad.values()) else "PASS", f"rows not in exactly one split: {bad}")

    t_det, l_det = np.r_[D.pos_t, D.noise_t], np.concatenate([D.pl, D.nl])
    spans = {}
    for name, t, lab in (("detection", t_det, l_det), ("magnitude", et, ml), ("hard_neg", D.hard_t, D.hl)):
        s = {k: (t[lab == k].min(), t[lab == k].max()) for k in SPL}
        spans[name] = s
        ok = s["tr"][1] <= s["va"][0] and s["va"][1] <= s["te"][0]
        rec(f"chronological_{name}", "PASS" if ok else "FAIL",
            "; ".join(f"{k} {iso(a)} .. {iso(b)}" for k, (a, b) in s.items())
            + f"; train end -> test start {(s['te'][0] - s['tr'][1]) / 86400:.0f} d",
            spans={k: [iso(a), iso(b)] for k, (a, b) in s.items()})
    rec("hard_neg_train_after_test", "INFO",
        f"train hard negatives start {iso(D.hard_t[D.hl == 'tr'].min())}, after the last test window "
        f"({iso(spans['detection']['te'][1])}): later-dated training data with no time overlap with any test "
        "window (overlap check below), so no test information, but the detection test is not a pure train-on-past test")

    def cut(keys, lab):
        return int((pd.DataFrame({"k": keys, "l": lab}).groupby("k")["l"].nunique() > 1).sum())
    cuts = {"quakes": cut(D.pos_t, D.pl), "noise_times": cut(D.noise_t, D.nl), "hard_declarations": cut(D.hard_t, D.hl)}
    rec("groups_cut_by_boundary", "WARN" if any(cuts.values()) else "PASS",
        f"groups with windows in two splits: {cuts} (magnitude has one sample per quake, cannot be cut)")

    # same-station waveform overlap; positives padded by the +-6 s pick search
    codes = np.asarray(network.CODES)
    sta = np.concatenate([codes[D.pos_sta], codes[D.noise_sta], D.hard_sta])
    t0 = np.r_[D.p_abs - 32, D.noise_t, D.hard_t - 75]
    t1 = np.r_[D.p_abs + 36, D.noise_t + 45, D.hard_t + 5]
    lab = np.concatenate([D.pl, D.nl, D.hl])
    kind = np.repeat(["pos", "noise", "hard"], [len(D.pl), len(D.nl), len(D.hl)])
    pairs = overlap_pairs(sta, t0, t1)
    cross = pair_kinds(lab, pairs)
    ki, kj = kind[pairs[:, 0]], kind[pairs[:, 1]]
    contam = int(((ki == "pos") ^ (kj == "pos")).sum())
    rec("det_waveform_overlap_cross_split", "FAIL" if cross.get("te-tr") else ("WARN" if cross else "PASS"),
        f"same-station overlapping windows in different splits: {dict(cross) or 'none'} "
        f"(of {len(pairs)} overlapping pairs)", pairs=dict(cross))
    rec("det_noise_window_contains_quake", "WARN" if contam else "PASS",
        f"{contam} noise/hard windows overlap a catalogued quake's event window at the same station")

    mp = et[row_ev] + locate.travel_time(row_dist, np.maximum(np.nan_to_num(edep[row_ev]), 0), corrected=False)
    mcross = pair_kinds(ml[row_ev], overlap_pairs(row_sta, mp - 12, mp + 32))
    rec("mag_waveform_overlap_cross_split", "FAIL" if mcross.get("te-tr") else ("WARN" if mcross else "PASS"),
        f"same-station overlapping station windows of quakes in different splits: {dict(mcross) or 'none'}",
        pairs=dict(mcross))

    h = [hashlib.blake2b(r.tobytes(), digest_size=12).digest() for a in (D.pos, D.noise, D.hard) for r in a]
    g = pd.DataFrame({"h": h, "l": lab}).groupby("h")["l"].agg(["size", "nunique"])
    ndup, ncross = int((g["size"] > 1).sum()), int((g["nunique"] > 1).sum())
    rec("det_identical_windows", "FAIL" if ncross else ("WARN" if ndup else "PASS"),
        f"{ndup} byte-identical window groups, {ncross} spanning two splits")

    o = np.argsort(et)
    dupm = np.flatnonzero((np.diff(et[o]) < 5) & (locate.haversine_km(elat[o][:-1], elon[o][:-1],
                                                                      elat[o][1:], elon[o][1:]) < 20))
    dcross = int(sum(ml[o[i]] != ml[o[i + 1]] for i in dupm))
    dpos = 0
    for s in np.unique(D.pos_sta):                    # same arrival at one station under two origin times
        i = np.flatnonzero(D.pos_sta == s)
        i = i[np.argsort(D.p_abs[i])]
        dpos += int(((np.diff(D.p_abs[i]) < 1.0) & (np.diff(D.pos_t[i]) != 0)).sum())
    rec("duplicate_catalog_events", "FAIL" if dcross else ("WARN" if len(dupm) or dpos else "PASS"),
        f"magnitude quakes < 5 s / 20 km apart: {len(dupm)} pairs ({dcross} across splits); detection windows "
        f"with the same arrival (< 1 s) under two origin times: {dpos}")

    ct, clat, clon, _ = catalog()
    ut, first = np.unique(D.pos_t, return_index=True)
    k = np.clip(np.searchsorted(ct, ut), 1, len(ct) - 1)
    k = np.where(np.abs(ct[k - 1] - ut) < np.abs(ct[k] - ut), k - 1, k)
    m = np.abs(ct[k] - ut) < 0.5
    links = {"detection": seq_links(ut[m], clat[k][m], clon[k][m], D.pl[first][m]),
             "magnitude": seq_links(et, elat, elon, ml)}
    for name, n in links.items():
        level = "FAIL" if n.get("tr->te") else ("WARN" if n.get("tr->va") else "PASS")
        rec(f"sequences_across_boundary_{name}", level,
            f"later-split quakes with an earlier-split quake <= 50 km in the 30 d before: {n or 'none'}"
            + (f" ({int((~m).sum())} detection quakes not matched in the catalog)" if name == "detection" else ""))

    cur = json.loads((V2 / "dataset_meta.json").read_text())
    for name, ckp, npz, keys in (("detector", dd.CKPT, dd.NPZ, ("start", "end", "det_pos", "stations")),
                                 ("magnitude", dm.CKPT, dm.NPZ, ("start", "end", "mag_events", "mag_rows", "stations"))):
        ck = torch.load(ckp, weights_only=False, map_location="cpu")
        meta = ck.get("dataset", {})
        diff = {k: (meta.get(k), cur.get(k)) for k in keys if meta.get(k) != cur.get(k)}
        newer = npz.stat().st_mtime > pd.Timestamp(ck["trained"]).timestamp()
        ok = not diff and not newer and list(ck["stations"]) == network.CODES
        rec(f"lineage_{name}", "PASS" if ok else "FAIL",
            f"trained {ck['trained']} (git {ck.get('git')}); {npz.name} written {iso(npz.stat().st_mtime)} UTC, "
            f"{'AFTER' if newer else 'before'} training; dataset meta differences: {diff or 'none'}")

    # replay day lists and fitted artifacts: which split periods did each touch?
    data_end = pd.Timestamp(cur["end"], tz="UTC").timestamp()
    det_va0, det_te0 = spans["detection"]["va"][0], spans["detection"]["te"][0]
    mag_va0, mag_te0 = spans["magnitude"]["va"][0], spans["magnitude"]["te"][0]

    def where(day):
        a = pd.Timestamp(day, tz="UTC").timestamp()
        b = a + 86400
        if a >= data_end:                              # after the event data: hard-negative date split, no magnitude data
            return ("tr" if b <= dd.HARD_VAL else "va" if a >= dd.HARD_VAL and b <= dd.HARD_TEST
                    else "te" if a >= dd.HARD_TEST else "mixed"), "post"
        f = lambda v0, t0: "tr" if b <= v0 else "va" if a >= v0 and b <= t0 else "te" if a >= t0 else "mixed"  # noqa: E731
        return f(det_va0, det_te0), f(mag_va0, mag_te0)

    days = lambda a, b: [str(x.date()) for x in pd.date_range(a, b, inclusive="left")]  # noqa: E731
    big = json.loads((V2 / "replay" / "bigtest" / "days.json").read_text())
    sw = json.loads((V2 / "replay" / "swarmtune" / "days.json").read_text())
    lists = {"calibration (replay_archive CALIBRATION)": (days("2026-09-29", "2026-10-02") + days("2020-09-07", "2020-09-14"),
                                                          {"va"}, {"va", "post"}),
             "swarm tuning (detection-only)": (sw["swarm"] + sw["quiet"], {"va"}, None),
             "replay TEST (replay_archive TEST)": (days("2026-10-02", "2026-10-05") + days("2026-08-18", "2026-08-25"),
                                                   {"te"}, {"te", "post"}),
             "80-day bigtest": (big["busy_60"] + big["random_20"], {"te"}, {"te"})}
    tuned = set(lists["calibration (replay_archive CALIBRATION)"][0]) | set(lists["swarm tuning (detection-only)"][0])
    for name, (dl, ok_det, ok_mag) in lists.items():
        w = {x: where(x) for x in dl}
        bad = {x: v for x, v in w.items() if v[0] not in ok_det or (ok_mag and v[1] not in ok_mag)}
        wrong = {x: v for x, v in bad.items() if "mixed" not in v}        # 'mixed' = the day straddles a boundary
        reused = sorted(set(dl) & tuned) if "TEST" in name or "bigtest" in name else []
        note = Counter(v[1] for v in w.values()) if ok_mag is None else None
        rec(f"days_{name.split(' (')[0].replace(' ', '_')}", "FAIL" if wrong or reused else ("WARN" if bad else "PASS"),
            f"{len(dl)} days; outside the allowed split (det, mag): {bad or 'none'}; also used for tuning: {reused or 'none'}"
            + (f"; magnitude split of these days (not used, detection-only): {dict(note)}" if note else ""))

    n_te = int(len(np.unique(row_ev[np.isin(row_ev, np.flatnonzero(ml == 'te')) & row_ok])))
    for fn in ("early_mag.json", "early_mag_T2.json"):
        j = json.loads((V2 / fn).read_text())
        ok = "train" in j.get("fit_on", "") and j.get("test_n") == n_te and (V2 / fn).stat().st_mtime > dm.NPZ.stat().st_mtime
        rec(f"quick_check_split_{fn}", "PASS" if ok else "FAIL",
            f"fit_on '{j.get('fit_on')}'; test_n {j.get('test_n')} vs {n_te} picked test quakes in the current split "
            "(coefficients are refit on train and compared in the `magnitude` section)")
    tt = json.loads(locate.TT_CORR.read_text())
    rec("tt_correction_fit_on_all_periods", "WARN",
        f"build_dataset.assemble fits the travel-time table on P picks of ALL quakes ({tt['n_picks']} picks, "
        "train+val+test). Neither model uses it in training; the locator does, so replay location errors on "
        "test days come from a 26-number table partly fit on test-period picks (small, but not held out)")


# ================================================================= neardup

def znorm(x):
    x = x - x.mean(1, keepdim=True)
    return x / (x.norm(dim=1, keepdim=True) + 1e-12)


def max_cc(Q, qsta, R, rsta, lags=range(-50, 51, 5), w=(100, 2900)):
    """Per query window: max |normalized correlation| over +-0.5 s lags with any reference window at its station."""
    out = np.zeros(len(Q), np.float32)
    for s in np.unique(qsta):
        qi, ri = np.flatnonzero(qsta == s), np.flatnonzero(rsta == s)
        if not len(ri):
            continue
        Rs = znorm(R[torch.from_numpy(ri).to(DEV), w[0]:w[1]])
        q = Q[torch.from_numpy(qi).to(DEV)]
        best = torch.zeros(len(qi), device=DEV)
        for L in lags:
            best = torch.maximum(best, (znorm(q[:, w[0] + L:w[1] + L]) @ Rs.T).abs().max(1).values)
        out[qi] = best.cpu().numpy()
    return out


def sec_neardup():
    D = det()
    gpu = lambda a: torch.from_numpy(a).to(DEV)  # noqa: E731
    at5 = lambda k: gpu(chunked_prep(D.pos, D.sp[k][0], D.p - 500))   # P at 5 s, as the evaluation  # noqa: E731
    sta = lambda k: D.pos_sta[D.sp[k][0]]  # noqa: E731
    R = at5("tr")
    Qte, Qva = at5("te"), at5("va")
    cc_te, cc_va = max_cc(Qte, sta("te"), R, sta("tr")), max_cc(Qva, sta("va"), R, sta("tr"))
    cc_null = max_cc(Qte.flip(1), sta("te"), R, sta("tr"))             # time-reversed queries: chance level
    del R, Qte, Qva
    Ntr, Nte = (gpu(chunked_prep(D.noise, D.sp[k][1], 0)) for k in ("tr", "te"))
    cc_noise = max_cc(Nte, D.noise_sta[D.sp["te"][1]], Ntr, D.noise_sta[D.sp["tr"][1]])
    del Ntr, Nte
    torch.cuda.empty_cache()
    share = lambda cc: {f">={t}": round(float(np.mean(cc >= t)), 4) for t in (0.5, 0.7, 0.9)}  # noqa: E731
    rec("det_near_duplicates", "INFO",
        f"share of windows with a same-station TRAIN window correlating at: test events {share(cc_te)}, "
        f"val events {share(cc_va)}, test noise {share(cc_noise)}; chance (time-reversed) {share(cc_null)}",
        test=share(cc_te), val=share(cc_va), noise=share(cc_noise), null=share(cc_null))

    model, thr = dd.load_ckpt(dd.CKPT, DEV)
    trig = Config.load().det_thresh
    out, best_thr = {}, {}
    for k, cc in (("te", cc_te), ("va", cc_va)):
        X, y, H = dd.eval_sets(D.pos, D.noise, D.hard, D.sp, D.hs, D.p, k)
        p = dd.predict(model, X, DEV)
        npos = int(y.sum())
        ph = dd.predict(model, H, DEV)
        best_thr[k] = dd.best_threshold(np.r_[p, ph], np.r_[y, np.zeros(len(ph))])   # as training does, on val
        if k == "te":
            slt, cl = sta_lta_scores(X), dd.clusters(D.d, D.sp, "te")
        res = {}
        for name, m in (("all", np.ones(npos, bool)), ("near_dup_cc>=0.7", cc >= 0.7), ("no_dup_cc<0.7", cc < 0.7)):
            if m.sum() < 5:
                continue
            sel = np.r_[m, np.ones(len(y) - npos, bool)]
            r = {"n_pos": int(m.sum()), "recall_at_trigger": float(np.mean(p[:npos][m] >= trig)),
                 "recall_at_thr": float(np.mean(p[:npos][m] >= thr))}
            if k == "te":
                r["auc"] = stats.bootstrap_ci(roc_auc_score, y[sel], p[sel], cl[sel], n_boot=1000)
                r["sta_lta_auc"] = float(roc_auc_score(y[sel], slt[sel]))
            else:
                r["auc"] = [float(roc_auc_score(y[sel], p[sel]))]
            res[name] = r
        out[k] = res
        print(f"    {k}: " + "; ".join(f"{n}: n={r['n_pos']} AUC {r['auc'][0]:.5f} recall@{trig:g} "
                                       f"{r['recall_at_trigger']:.3f}" for n, r in res.items()), flush=True)
    a, b = out["te"]["all"]["auc"], out["te"]["no_dup_cc<0.7"]["auc"]
    rec("det_auc_without_near_duplicates", "PASS" if b[0] >= a[1] else "WARN",
        f"test AUC all {a[0]:.5f} (CI {a[1]:.5f}-{a[2]:.5f}); events with no train near-duplicate {b[0]:.5f} "
        f"(CI {b[1]:.5f}-{b[2]:.5f}); val no-duplicate {out['va']['no_dup_cc<0.7']['auc'][0]:.5f}", strata=out)
    rec("det_threshold_from_validation", "PASS" if abs(best_thr["va"] - thr) < 1e-4 else "FAIL",
        f"checkpoint threshold {thr:.6f}; recomputed on validation {best_thr['va']:.6f}; "
        f"a test-chosen one would be {best_thr['te']:.6f}")


# ================================================================= magnitude

class LeanData(dm.Data):
    """demo_magnitude.Data without the full float32 copy in RAM: unit-peak windows go to the GPU in chunks.
    Also keeps each row's raw peak in the first 2 / 4 s of P (the quick-check inputs)."""

    def __init__(self, device):
        d = np.load(dm.NPZ)
        assert list(d["stations"]) == network.CODES, "dataset built on a different network"
        self.mag = d["mag"].astype(np.float32)
        self.ev_t, self.ev_lat, self.ev_lon = d["ev_time"], d["ev_lat"], d["ev_lon"]
        self.row_ev, self.row_sta, self.row_dist, self.row_ok = d["row_ev"], d["row_sta"], d["row_dist"], d["row_pick_ok"]
        self.coords, self.S, self.device = network.COORDS, len(network.CODES), device
        self.rows_of = [np.flatnonzero(self.row_ev == e) for e in range(len(self.mag))]
        xs, s = d["x"], d["s"]
        self.x = torch.empty(xs.shape, dtype=torch.float32, device=device)
        self.logpeak = np.empty(len(xs), np.float32)
        self.early = {T: np.empty(len(xs), np.float32) for T in (2, 4)}
        for a in range(0, len(xs), 2048):
            x = xs[a:a + 2048].astype(np.float32) * s[a:a + 2048, :, None]
            peak = np.abs(x[:, :, dm.OFF:dm.OFF + dm.NPTS]).max(axis=(1, 2)) + 1e-12
            self.logpeak[a:a + 2048] = np.log10(peak)
            for T in self.early:
                self.early[T][a:a + 2048] = np.abs(x[:, :, 600:600 + 100 * T]).max(axis=(1, 2)) + 1e-12
            self.x[a:a + 2048] = torch.from_numpy(x / peak[:, None, None]).to(device)
        del xs


def feats(data, evs):
    return np.concatenate([dm.aux_feats(*data.batch(evs[i:i + 64])[1:]) for i in range(0, len(evs), 64)])


def sec_magnitude():
    data = LeanData(DEV)
    tr, va, te = dm.split_chrono(data.ev_t)
    y, yte = data.mag, data.mag[te]
    models, norms, _ = dm.load_ensemble(dm.CKPT, adjacency(data.coords.astype(np.float32)), DEV)

    tr_rows = np.isin(data.row_ev, tr)
    ftr, fall = feats(data, tr), feats(data, np.arange(len(y)))
    want = {"la_mu": data.logpeak[tr_rows].mean(), "la_sd": data.logpeak[tr_rows].std() + 1e-6}
    ok = (abs(norms["la_mu"] - want["la_mu"]) < 1e-4 and abs(norms["la_sd"] - want["la_sd"]) < 1e-4
          and np.allclose(norms["am"], ftr.mean(0), atol=1e-4) and np.allclose(norms["asd"], ftr.std(0) + 1e-6, atol=1e-4))
    rec("mag_normalizers_train_only", "PASS" if ok else "FAIL",
        f"checkpoint la_mu {norms['la_mu']:.5f} vs train {want['la_mu']:.5f} (all data {data.logpeak.mean():.5f}); "
        f"feature means match train: {np.allclose(norms['am'], ftr.mean(0), atol=1e-4)} "
        f"(all-data means differ by up to {np.abs(fall.mean(0) - ftr.mean(0)).max():.4f})")

    for T, fn in ((4, "early_mag.json"), (2, "early_mag_T2.json")):
        j = json.loads((V2 / fn).read_text())
        A = np.c_[np.log10(data.early[T]), np.log10(np.maximum(data.row_dist, 1.0)), np.ones(len(data.row_ev))]
        fit = lambda rows: np.linalg.lstsq(A[rows], y[data.row_ev[rows]], rcond=None)[0]  # noqa: E731
        c_tr, c_all = fit(tr_rows & data.row_ok), fit(data.row_ok)
        shipped = np.array([j["a"], j["b"], j["c"]])
        ok = j["T_s"] == T and np.allclose(shipped, c_tr, atol=1e-4)
        rec(f"quick_check_coefficients_{fn}", "PASS" if ok else "FAIL",
            f"shipped a,b,c {np.round(shipped, 4).tolist()}; refit on train {np.round(c_tr, 4).tolist()}; "
            f"refit on all data {np.round(c_all, 4).tolist()}")

    ens = lambda evs, **kw: np.mean([dm.run(m, data, evs, norms, **kw) for m in models], axis=0)  # noqa: E731
    p = ens(te)
    base = LinearRegression().fit(ftr, y[tr]).predict(feats(data, te))
    shipped = json.loads((ROOT / "data" / "processed" / "magnitude_demo.json").read_text())
    rec("mag_reproduces", "PASS" if abs(stats.r2(yte, p) - shipped["ens_r2"]) < 0.005 else "WARN",
        f"ensemble test R2 {stats.r2(yte, p):.4f} (published {shipped['ens_r2']:.4f}), baseline {stats.r2(yte, base):.4f}")

    # memorization: does the deep model's edge over the baseline grow near training quakes?
    dmin = np.array([locate.haversine_km(data.ev_lat[e], data.ev_lon[e], data.ev_lat[tr], data.ev_lon[tr]).min()
                     for e in te])
    strata = {}
    for lo, hi in ((0, 2), (2, 5), (5, 15), (15, 1e9)):
        m = (dmin >= lo) & (dmin < hi)
        if m.sum() < 10:
            continue
        edge = stats.paired_bootstrap(stats.mae, yte[m], base[m], p[m], n_boot=1000)[:3]
        strata[f"{lo}-{hi if hi < 1e9 else 'inf'} km"] = {
            "n": int(m.sum()), "mae_deep": stats.mae(yte[m], p[m]), "mae_base": stats.mae(yte[m], base[m]),
            "bias_deep": float(np.mean(p[m] - yte[m])), "edge_mae_base_minus_deep": edge}
    for k, v in strata.items():
        print(f"    nearest train quake {k}: n={v['n']} MAE deep {v['mae_deep']:.3f} base {v['mae_base']:.3f} "
              f"edge {v['edge_mae_base_minus_deep'][0]:+.3f} (CI {v['edge_mae_base_minus_deep'][1]:+.3f}.."
              f"{v['edge_mae_base_minus_deep'][2]:+.3f})", flush=True)
    s = list(strata.values())
    grows = s[0]["edge_mae_base_minus_deep"][1] > s[-1]["edge_mae_base_minus_deep"][2]
    rec("mag_memorization_by_distance_to_train", "WARN" if grows else "PASS",
        f"deep-model MAE edge over the baseline nearest vs farthest stratum: {s[0]['edge_mae_base_minus_deep'][0]:+.3f} vs "
        f"{s[-1]['edge_mae_base_minus_deep'][0]:+.3f} ({'grows near training quakes' if grows else 'no significant growth'})",
        strata=strata)

    # catalog-derived inputs: unpicked rows are aligned on the catalog-predicted P; distances use the catalog epicentre
    rows_all = data.rows_of
    data.rows_of = [r[data.row_ok[r]] for r in rows_all]
    has = np.array([len(data.rows_of[e]) > 0 for e in te])
    p_pick = ens(te[has])
    data.rows_of = rows_all
    p_loc = ens(te, loc_err_km=10.0)
    r2a, r2p, r2l = stats.r2(yte[has], p[has]), stats.r2(yte[has], p_pick), stats.r2(yte, p_loc)
    rec("mag_catalog_derived_inputs", "PASS" if min(r2a - r2p, stats.r2(yte, p) - r2l) < 0.02 else "WARN",
        f"test R2 {r2a:.4f} -> {r2p:.4f} with only picked rows (no catalog-time alignment, n={int(has.sum())}); "
        f"{stats.r2(yte, p):.4f} -> {r2l:.4f} with the epicentre moved ~10 km (published live-like 3-6 stations: "
        f"{shipped.get('live_like_r2', float('nan')):.4f})")


# ================================================================= shortcut

def isolated(D, ct, clat, clon, cmag):
    """Event windows whose pre-P segment is screened like a noise window: no OTHER catalogued M>=1 <= 150 km
    in the 150 s before it (through P) and no M>=3 <= 500 km in the 300 s before."""
    ok = np.ones(len(D.pos_t), bool)
    s0 = D.p_abs - 26
    lo, hi = np.searchsorted(ct, s0 - 300), np.searchsorted(ct, D.p_abs)
    sc = network.COORDS[D.pos_sta]
    for k in range(len(ok)):
        j = np.arange(lo[k], hi[k])
        j = j[np.abs(ct[j] - D.pos_t[k]) > 0.5]
        if len(j):
            dk = locate.haversine_km(sc[k, 0], sc[k, 1], clat[j], clon[j])
            ok[k] = not (((ct[j] >= s0[k] - 150) & (dk <= 150)) | ((cmag[j] >= 3) & (dk <= 500))).any()
    return ok


def balanced(sta_pos, sta_neg, rng):
    """Equal positives and negatives at every station, so station identity carries no label."""
    ip, ineg = [], []
    for s in np.intersect1d(sta_pos, sta_neg):
        a, b = np.flatnonzero(sta_pos == s), np.flatnonzero(sta_neg == s)
        k = min(len(a), len(b))
        ip += list(rng.choice(a, k, replace=False))
        ineg += list(rng.choice(b, k, replace=False))
    return np.array(ip, int), np.array(ineg, int)


def seg_feats(arr, idx, start):
    """Probe features of 20 s segments arr[i, start:start+SEG]: log band-power shares 1-50 Hz, kurtosis and crest
    factor (after det_prep), and the share of distinct float16 values (storage quantization)."""
    f = np.fft.rfftfreq(SEG, 1 / SR)
    out = []
    for a in range(0, len(idx), 2048):
        raw = np.stack([arr[i, start:start + SEG] for i in idx[a:a + 2048]])
        x = det_prep(raw)
        pw = np.abs(np.fft.rfft(x, axis=-1)) ** 2
        tot = pw[:, f >= 1].sum(-1)
        bands = [np.log10(pw[:, (f >= lo) & (f < hi)].sum(-1) / tot + 1e-12) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
        crest = np.log10(np.abs(x).max(-1) / (x.std(-1) + 1e-12))
        out.append(np.c_[np.array(bands).T, kurtosis(x, axis=-1), crest, [len(np.unique(r)) / SEG for r in raw]])
    return np.concatenate(out)


GROUPS = {"all": slice(None), "bands 1-18 Hz": slice(0, 5), "bands 18-50 Hz": slice(5, 8), "shape": slice(8, 10),
          "float16 storage": slice(10, 11)}


def pre_p_sets(D, iso_mask, rng):
    """Station-balanced (isolated pre-P positive, noise) index pairs for train and test."""
    out = {}
    for k in ("tr", "te"):
        pi, ni = D.sp[k]
        pi = pi[iso_mask[pi]]
        bp, bn = balanced(D.pos_sta[pi], D.noise_sta[ni], rng)
        out[k] = (pi[bp], ni[bn])
    return out


def sec_shortcut():
    D = det()
    assert D.p >= 2600, "pre-P segment needs 26 s before P"
    pre0 = D.p - 2600
    model, thr = dd.load_ckpt(dd.CKPT, DEV)
    trig = Config.load().det_thresh
    iso_mask = isolated(D, *catalog())
    pi, ni = D.sp["te"]
    print(f"    isolated event windows: {iso_mask.mean():.3f} of all, {iso_mask[pi].mean():.3f} of test", flush=True)

    s_pre = dd.predict(model, chunked_prep(D.pos, pi, pre0, SEG), DEV)
    s_ctl = dd.predict(model, chunked_prep(D.pos, pi, D.p - 500, SEG), DEV)        # control: P at 5 s of 20 s
    s_noi = dd.predict(model, chunked_prep(D.noise, ni, 0, SEG), DEV)
    s_hard = dd.predict(model, chunked_prep(D.hard, D.hs["te"], 0, SEG), DEV)
    m = iso_mask[pi]
    y = np.r_[np.ones(m.sum()), np.zeros(len(ni))]
    cl = np.r_[D.pos_t[pi][m], -D.noise_t[ni]]
    auc_pre = stats.bootstrap_ci(roc_auc_score, y, np.r_[s_pre[m], s_noi], cl, n_boot=1000)
    auc_ctl = roc_auc_score(np.r_[np.ones(len(pi)), np.zeros(len(ni))], np.r_[s_ctl, s_noi])
    rate = {n: {"trigger": float(np.mean(s >= trig)), "thr": float(np.mean(s >= thr))}
            for n, s in (("pre_p_isolated", s_pre[m]), ("pre_p_all", s_pre), ("noise", s_noi), ("live_hard", s_hard))}
    ok = auc_pre[0] <= 0.65 and rate["pre_p_isolated"]["trigger"] <= max(2 * rate["noise"]["trigger"],
                                                                         rate["noise"]["trigger"] + 0.01)
    rec("detector_on_pre_p_noise", "PASS" if ok else ("WARN" if auc_pre[0] <= 0.8 else "FAIL"),
        f"production detector, 20 s windows, test split: AUC(pre-P noise of isolated event windows vs noise windows) "
        f"{auc_pre[0]:.3f} (CI {auc_pre[1]:.3f}-{auc_pre[2]:.3f}); control with the P inside {auc_ctl:.4f}; "
        f"share >= live trigger {trig:g}: " + ", ".join(f"{n} {v['trigger']:.4f}" for n, v in rate.items()),
        rates=rate, auc=auc_pre, control_auc=auc_ctl)

    rng = np.random.default_rng(0)
    sets = pre_p_sets(D, iso_mask, rng)
    F = {k: (seg_feats(D.pos, sets[k][0], pre0), seg_feats(D.noise, sets[k][1], 0)) for k in ("tr", "te")}
    uq = {"pre_p_test": np.quantile(F["te"][0][:, 10], [0.05, 0.5]), "noise_test": np.quantile(F["te"][1][:, 10], [0.05, 0.5])}
    probe = {}
    for g, cols in GROUPS.items():
        Xtr, Xte = (np.r_[F[k][0][:, cols], F[k][1][:, cols]] for k in ("tr", "te"))
        ytr, yte = (np.r_[np.ones(len(F[k][0])), np.zeros(len(F[k][1]))] for k in ("tr", "te"))
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr, ytr)
        probe[g] = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    a = probe["all"]
    rec("feature_probe_pre_p_vs_noise", "PASS" if a <= 0.65 else ("WARN" if a <= 0.8 else "FAIL"),
        f"gradient boosting on station-balanced isolated pre-P vs noise (train n={len(F['tr'][0])}+{len(F['tr'][1])}, "
        f"test n={len(F['te'][0])}+{len(F['te'][1])}), test AUC by feature group: "
        + ", ".join(f"{g} {v:.3f}" for g, v in probe.items())
        + f"; mean log10 power share 18-25/25-35/35-50 Hz: pre-P {np.round(F['te'][0][:, 5:8].mean(0), 2).tolist()}, "
          f"noise {np.round(F['te'][1][:, 5:8].mean(0), 2).tolist()}"
        + f"; distinct-float16 share 5th pct/median: pre-P {np.round(uq['pre_p_test'], 3).tolist()}, "
          f"noise {np.round(uq['noise_test'], 3).tolist()}", auc=probe)

    def meta(pi, ni):
        sta, t = np.r_[D.pos_sta[pi], D.noise_sta[ni]], np.r_[D.pos_t[pi], D.noise_t[ni]]
        h = (t % 86400) / 86400 * 2 * np.pi
        return np.c_[np.eye(len(network.CODES))[sta], np.sin(h), np.cos(h)], np.r_[np.ones(len(pi)), np.zeros(len(ni))]
    lr = LogisticRegression(max_iter=2000).fit(*meta(*D.sp["tr"]))
    Xm, ym = meta(pi, ni)
    auc_meta = roc_auc_score(ym, lr.predict_proba(Xm)[:, 1])

    X, yv, _ = dd.eval_sets(D.pos, D.noise, D.hard, D.sp, D.hs, D.p, "te")
    pt = dd.predict(model, X, DEV)
    st = np.r_[D.pos_sta[pi], D.noise_sta[ni]]
    per = [(roc_auc_score(yv[st == s], pt[st == s]), (st == s).sum()) for s in np.unique(st) if len(np.unique(yv[st == s])) == 2]
    within = float(np.average([a for a, _ in per], weights=[n for _, n in per]))
    pooled = float(roc_auc_score(yv, pt))
    rec("station_prior", "PASS" if within >= pooled - 5e-4 else "WARN",
        f"station + hour-of-day alone predict the label with test AUC {auc_meta:.3f} (class mix differs by station); "
        f"detector AUC pooled {pooled:.5f} vs within-station (weighted, {len(per)} stations) {within:.5f}")

    # does the detector lean on the band above the common 18 Hz low-pass (where the probe finds a processing
    # signature)? Remove it from BOTH classes and re-score.
    X = sosfilt(butter(8, 16.0, btype="lowpass", fs=SR, output="sos"), X, axis=-1)
    X = ((X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-12)).astype(np.float32)
    p2 = dd.predict(model, X, DEV)
    npos = int(yv.sum())
    a2 = float(roc_auc_score(yv, p2))
    r1, r2 = float(np.mean(pt[:npos] >= trig)), float(np.mean(p2[:npos] >= trig))
    f1, f2 = float(np.mean(pt[npos:] >= trig)), float(np.mean(p2[npos:] >= trig))
    rec("detector_without_16_50_hz", "PASS" if pooled - a2 < 1e-3 and r1 - r2 < 0.01 else "WARN",
        f"test set with everything above 16 Hz removed from both classes: AUC {pooled:.5f} -> {a2:.5f}, event recall at "
        f"the live trigger {r1:.4f} -> {r2:.4f}, noise false-trigger rate {f1:.4f} -> {f2:.4f}")


# ================================================================= probe / shuffle (GPU training)

def train_det(batches, epochs, seed):
    """A DetectorNet with demo_detect.train_one's optimizer; batches(rng) yields (X, y) for one epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DetectorNet().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        model.train()
        for X, y in batches(rng):
            X = X * rng.choice([-1.0, 1.0], (len(X), 1)).astype(np.float32)
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(torch.tensor(X, device=DEV)), torch.tensor(y, dtype=torch.float32, device=DEV))
            loss.backward()
            opt.step()
        sched.step()
    return model


def sec_probe(epochs=6, L=1800):
    D = det()
    pre0 = D.p - 2600
    iso_mask = isolated(D, *catalog())
    sets = pre_p_sets(D, iso_mask, np.random.default_rng(0))
    ptr, ntr = sets["tr"]

    def batches(rng):
        o_p, o_n = rng.permutation(ptr), rng.permutation(ntr)
        for b in range(0, min(len(o_p), len(o_n)), 128):
            pi, ni = o_p[b:b + 128], o_n[b:b + 128]
            X = np.r_[chunked_prep(D.pos, pi, pre0 + rng.integers(0, SEG - L + 1, len(pi)), L),
                      chunked_prep(D.noise, ni, rng.integers(0, D.noise.shape[1] - L + 1, len(ni)), L)]
            yield X, np.r_[np.ones(len(pi)), np.zeros(len(ni))]
    model = train_det(batches, epochs, 0)
    pte, nte = sets["te"]
    X = np.r_[chunked_prep(D.pos, pte, pre0, L), chunked_prep(D.noise, nte, 0, L)]
    y = np.r_[np.ones(len(pte)), np.zeros(len(nte))]
    auc = stats.bootstrap_ci(roc_auc_score, y, dd.predict(model, X, DEV), np.r_[D.pos_t[pte], -D.noise_t[nte]], n_boot=1000)
    rec("trained_probe_pre_p_vs_noise", "PASS" if auc[0] <= 0.65 else ("WARN" if auc[0] <= 0.8 else "FAIL"),
        f"detector architecture trained {epochs} epochs on station-balanced isolated pre-P (no quake) vs noise windows: "
        f"test AUC {auc[0]:.3f} (CI {auc[1]:.3f}-{auc[2]:.3f}), n={len(pte)}+{len(nte)}; 0.5 = nothing but the quake "
        "separates the classes", auc=auc)


def sec_shuffle():
    shuffle_detector()                                  # separate functions: each frees its data on return
    torch.cuda.empty_cache()
    shuffle_magnitude()


def shuffle_detector(n=8000, epochs=3):
    D = det()
    rng = np.random.default_rng(0)
    pi, ni = rng.choice(D.sp["tr"][0], n, replace=False), rng.choice(D.sp["tr"][1], n, replace=False)
    Xtr = np.r_[chunked_prep(D.pos, pi, dd.pos_starts(n, D.p, rng)), chunked_prep(D.noise, ni, dd.neg_starts(D.noise, n, rng))]
    y = np.r_[np.ones(n), np.zeros(n)].astype(np.float32)
    Xte, yte, _ = dd.eval_sets(D.pos, D.noise, D.hard, D.sp, D.hs, D.p, "te")
    cl = dd.clusters(D.d, D.sp, "te")

    def auc_of(labels_, seed):
        batches = lambda r: ((Xtr[b], labels_[b]) for b in np.array_split(r.permutation(len(labels_)), len(labels_) // 256))  # noqa: E731
        return stats.bootstrap_ci(roc_auc_score, yte, dd.predict(train_det(batches, epochs, seed), Xte, DEV), cl, n_boot=500)
    ctl = auc_of(y, 0)
    shuf = [auc_of(np.random.default_rng(100 + s).permutation(y), s) for s in range(3)]
    # one-sided: a leak pushes permuted-label AUC UP toward the control. A random-label net still learns some function
    # of the input, and quake vs noise windows differ so much that its AUC scatters well around 0.5 in BOTH directions.
    ok = ctl[0] >= 0.95 and all(a[2] < 0.6 for a in shuf)
    rec("det_label_permutation", "PASS" if ok else "FAIL",
        f"{n}+{n} train windows, {epochs} epochs: true labels test AUC {ctl[0]:.4f}; permuted labels "
        + ", ".join(f"{a[0]:.3f} (CI {a[1]:.3f}-{a[2]:.3f})" for a in shuf)
        + " (a leak would push these toward the control; below 0.5 is the random-function scatter)", control=ctl, shuffled=shuf)


def shuffle_magnitude():
    data = LeanData(DEV)
    tr, va, te = dm.split_chrono(data.ev_t)
    yall = data.mag
    Ahat = adjacency(data.coords.astype(np.float32))
    tr_rows = np.isin(data.row_ev, tr)
    norms = {"la_mu": float(data.logpeak[tr_rows].mean()), "la_sd": float(data.logpeak[tr_rows].std() + 1e-6)}
    f = feats(data, tr)
    norms["am"], norms["asd"] = f.mean(0), f.std(0) + 1e-6

    def r2_of(ytrain, seed, epochs=8):                 # demo_magnitude's training loop, shorter
        torch.manual_seed(seed)
        r = np.random.default_rng(seed)
        model = dm.build_model(Ahat, DEV)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            model.train()
            for b in np.array_split(r.permutation(tr), max(1, len(tr) // 32)):
                batch = data.batch(b, rng=r, loc_err_km=8.0, keep="train", jitter=50)
                opt.zero_grad()
                nn.functional.mse_loss(dm.forward(model, *batch, norms, DEV), torch.tensor(ytrain[b], device=DEV)).backward()
                opt.step()
            sched.step()
        return stats.r2(yall[te], dm.run(model, data, te, norms))
    ctl = r2_of(yall, 0)
    yperm = yall.copy()
    yperm[tr] = np.random.default_rng(1).permutation(yall[tr])
    shuf = r2_of(yperm, 1)
    rec("mag_label_permutation", "PASS" if ctl >= 0.8 and shuf <= 0.05 else "FAIL",
        f"8 epochs, 1 seed: true labels test R2 {ctl:.3f}; magnitudes permuted across train quakes {shuf:.3f} (expected <= 0)",
        control=ctl, shuffled=shuf)


SECTIONS = {"splits": sec_splits, "neardup": sec_neardup, "magnitude": sec_magnitude, "shortcut": sec_shortcut,
            "probe": sec_probe, "shuffle": sec_shuffle}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section", choices=[*SECTIONS, "all"])
    args = ap.parse_args()
    for name in (SECTIONS if args.section == "all" else [args.section]):
        print(f"\n=== {name} ===", flush=True)
        SECTIONS[name]()
        save(name)
        torch.cuda.empty_cache()
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
