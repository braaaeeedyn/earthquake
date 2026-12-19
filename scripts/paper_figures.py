"""Figures for the conference paper's Methods section -> paper/fig*.png (300 dpi) + .pdf.

  python scripts/paper_figures.py

Fig. 1 option 1  station map + one held-out record (magnitude.npz, raw event cache)
Fig. 1 option 5  moveout of one held-out M4.2 across the network (raw event cache)
Fig. 2 options   1 live chain, 2 offline/online paths, 3 alert latency (bigtest summary.json),
                 4 confirmation/alert logic, 5 QuakeOps update loop
Raw event windows (data/raw/v2/events/<id>.npz) start PRE_S before the uncorrected predicted P at
the catalog depth, the same timing build_dataset.py used to cut them.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from eq import locate, network, seismic  # noqa: E402

OUT = ROOT / "paper"
SR = 100
INK, MID, LIGHT, FILL = "#111111", "#6b6b6b", "#b5b5b5", "#eeeeee"
W2, W1 = 7.16, 3.5                      # IEEE double / single column width (in)
FIG1_EVENT = "ci41533752"               # M3.5, 2026-08-23, test period, recorded at MPM 32 km
FIG1_STATION = "MPM"
LABEL_LEFT = {"PASC"}                   # station labels drawn left of the marker (BFS sits just east)
MOVEOUT_EVENT = "ci39756418"            # M4.2, 2024-01-25, test period, 11 stations 20-197 km, all picked
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


# ---------------------------------------------------------------- maps and waveforms

def land_rings():
    t = (ROOT / "app/src/socalOutline.ts").read_text()
    return json.loads(re.sub(r",\s*\]\s*;?\s*$", "]", t[t.index("= [") + 2:].strip()))


def basemap(ax, lon, lat):
    for ring in land_rings():
        ax.add_patch(Polygon(ring, closed=True, fc=FILL, ec=LIGHT, lw=0.5, zorder=0))
    ax.set_xlim(*lon)
    ax.set_ylim(*lat)
    ax.set_aspect(1 / np.cos(np.radians(np.mean(lat))))
    ax.xaxis.set_major_formatter(lambda v, _: f"{-v:.0f}°W")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}°N")
    ax.spines[["top", "right"]].set_visible(True)


def station_label(ax, code, lon, lat):
    left = code in LABEL_LEFT
    ax.text(lon + (-0.09 if left else 0.09), lat + 0.05, code, fontsize=5.5, ha="right" if left else "left", zorder=4)


def raw_event(ev_id, depth):
    """Cached event windows -> (station idx, dist km, (n,3,N) m/s, (n,N) s after origin)."""
    z = np.load(ROOT / "data/raw/v2/events" / f"{ev_id}.npz")
    x = seismic.unpack(z["x"], z["s"])           # response removed + 18 Hz low-pass (seismic.to_zne)
    tp = locate.travel_time(z["dist"], max(depth, 0.0), corrected=False)
    t = tp[:, None] - seismic.PRE_S + np.arange(x.shape[2]) / SR
    return z["sta"], z["dist"], x, t


def pick(z):
    """Same picker and +-6 s search as build_dataset.py -> sample index or None."""
    pre = int(seismic.PRE_S * SR)
    p, snr = locate.pick_p(z, pre - 6 * SR, pre + 6 * SR)
    return p if p is not None and snr >= 3 else None


def mag_size(m):
    return 0.5 * 3.0 ** (np.asarray(m) - 2.0)


def fig1_opt1(mz):
    e = int(np.flatnonzero(mz["ev_id"] == FIG1_EVENT)[0])
    sta, dist, x, t = raw_event(FIG1_EVENT, float(mz["ev_depth"][e]))
    k = [j for j, i in enumerate(sta) if network.CODES[i] == FIG1_STATION][0]
    p = pick(x[k, 0])
    tP = t[k, p]

    fig = plt.figure(figsize=(W2, 3.15))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.0], wspace=0.22, hspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    basemap(ax, (-121.6, -113.8), (31.8, 37.0))
    o = np.argsort(mz["mag"])
    ax.scatter(mz["ev_lon"][o], mz["ev_lat"][o], s=mag_size(mz["mag"][o]), fc="none", ec=MID, lw=0.3,
               alpha=0.55, zorder=1)
    lat, lon = network.COORDS[:, 0], network.COORDS[:, 1]
    ax.scatter(lon, lat, marker="^", s=34, c=INK, ec="white", lw=0.5, zorder=3)
    for c, la, lo in zip(network.CODES, lat, lon):
        station_label(ax, c, lo, la)
    ax.scatter(mz["ev_lon"][e], mz["ev_lat"][e], marker="*", s=90, c="white", ec=INK, lw=0.8, zorder=5)
    hs = [Line2D([], [], marker="^", ls="", mfc=INK, mec="white", ms=6, label="Station (19)"),
          Line2D([], [], marker="*", ls="", mfc="white", mec=INK, ms=9, label="Event in (B)")]
    hs += [Line2D([], [], marker="o", ls="", mfc="none", mec=MID, ms=np.sqrt(mag_size(m)), label=f"M{m}")
           for m in (3, 5, 7)]
    ax.legend(handles=hs, loc="upper right", fontsize=6.5, handletextpad=0.3, labelspacing=0.5,
              borderaxespad=0.3)
    label(ax, "(A)", x=-0.12)

    ax0 = None
    lo_, hi_ = tP - 7, tP + 30
    m = (t[k] >= lo_) & (t[k] <= hi_)
    peak = np.abs(x[k][:, m]).max() * 1e6
    for j, comp in enumerate("ZNE"):
        a = fig.add_subplot(gs[j, 1], sharex=ax0, sharey=ax0)
        ax0 = ax0 or a
        a.axvspan(tP - 5, tP + 25, color=FILL, lw=0, zorder=0)
        a.axvspan(tP, tP + 4, color="#d6d6d6", lw=0, zorder=0)
        a.plot(t[k][m], x[k, j][m] * 1e6, color=INK, lw=0.45, zorder=2)
        a.axvline(tP, color=INK, ls="--", lw=0.7, zorder=3)
        a.text(0.995, 0.92, comp, transform=a.transAxes, ha="right", va="top", fontsize=7.5)
        a.set_ylim(-1.1 * peak, 1.1 * peak)
        if j < 2:
            a.tick_params(labelbottom=False)
        if j == 1:
            a.set_ylabel("Ground velocity (µm/s)")
        if j == 0:
            a.text(tP + 0.3, 1.02 * peak, "P", fontsize=7.5, va="top")
            a.text(tP + 2, 1.24 * peak, "quick check (4 s)", fontsize=6.5, ha="center", va="bottom")
            a.text(tP + 19.0, 1.24 * peak, "magnitude window (30 s)", fontsize=6.5, ha="center", va="bottom")
            label(a, "(B)", x=-0.1, y=1.13)
    a.set_xlim(lo_, hi_)
    a.set_xlabel(f"Time after origin (s)   [{FIG1_STATION}, {dist[k]:.0f} km, M{mz['mag'][e]:.1f}]")
    save(fig, "fig1_option1_network_and_record")
    when = pd.to_datetime(mz["ev_time"][e], unit="s")
    print(f"  (B) {FIG1_EVENT} {when:%Y-%m-%d %H:%M} UTC M{mz['mag'][e]:.2f} at {FIG1_STATION} {dist[k]:.1f} km,"
          f" P at {tP:.2f} s, peak {peak:.0f} um/s")


def fig1_opt5(mz):
    e = int(np.flatnonzero(mz["ev_id"] == MOVEOUT_EVENT)[0])
    elat, elon = float(mz["ev_lat"][e]), float(mz["ev_lon"][e])
    sta, dist, x, t = raw_event(MOVEOUT_EVENT, float(mz["ev_depth"][e]))
    picks = [pick(x[k, 0]) for k in range(len(sta))]
    tpick = np.array([t[k, p] if p is not None else np.nan for k, p in enumerate(picks)])

    fig = plt.figure(figsize=(W2, 3.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    basemap(ax, (elon - 2.7, elon + 2.3), (elat - 2.0, elat + 1.9))
    rest = [i for i in range(len(network.CODES)) if i not in set(sta)]
    ax.scatter(network.COORDS[rest, 1], network.COORDS[rest, 0], marker="^", s=26, fc="white", ec=LIGHT, lw=0.7)
    got = np.isfinite(tpick)
    ax.scatter(network.COORDS[sta[~got], 1], network.COORDS[sta[~got], 0], marker="^", s=44, fc="white", ec=INK,
               lw=0.6, zorder=3)
    sc = ax.scatter(network.COORDS[sta[got], 1], network.COORDS[sta[got], 0], c=tpick[got], cmap="Greys",
                    vmin=0, vmax=np.nanmax(tpick) * 1.05, marker="^", s=44, ec=INK, lw=0.6, zorder=3)
    for i in sta:
        station_label(ax, network.CODES[i], network.COORDS[i, 1], network.COORDS[i, 0])
    ax.scatter(elon, elat, marker="*", s=110, c="white", ec=INK, lw=0.8, zorder=4)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.03)
    cb.set_label("P pick (s after origin)")
    cb.outline.set_linewidth(0.5)
    label(ax, "(A)", x=-0.12)

    a = fig.add_subplot(gs[1])
    dd = np.linspace(0, 205, 300)
    a.plot(locate.travel_time(dd), dd, color=INK, lw=0.9, zorder=3, label="Predicted P, Eq. (1)")
    ly = -np.inf
    for k in np.argsort(dist):
        m = (t[k] >= -2) & (t[k] <= 45)
        z = x[k, 0][m] / np.abs(x[k, 0][m]).max()
        a.plot(t[k][m], dist[k] + 6.5 * z, color=MID, lw=0.35, zorder=1)
        ly = max(dist[k], ly + 7.5)                  # keep station labels from overlapping
        a.text(45.6, ly, network.CODES[sta[k]], fontsize=5.5, va="center")
        if np.isfinite(tpick[k]):
            a.plot([tpick[k]] * 2, [dist[k] - 7, dist[k] + 7], color=INK, lw=1.3, zorder=4)
    a.plot([], [], color=INK, marker="|", ms=8, mew=1.3, ls="", label="AIC-refined pick")
    a.set_xlim(-2, 45)
    a.set_ylim(0, 212)
    a.set_xlabel("Time after origin (s)")
    a.set_ylabel("Epicentral distance (km)")
    a.legend(loc="upper left", fontsize=6.5, borderaxespad=0.2, frameon=True, facecolor="white", edgecolor="none",
             framealpha=1)
    label(a, "(B)", x=-0.1)
    save(fig, "fig1_option5_moveout")
    when = pd.to_datetime(mz["ev_time"][e], unit="s")
    print(f"  {MOVEOUT_EVENT} {when:%Y-%m-%d %H:%M} UTC M{mz['mag'][e]:.2f}; {got.sum()}/{len(sta)} picked")


# ---------------------------------------------------------------- diagrams

def canvas(w, h):
    """Axes in isotropic units: x 0..100 across the figure width."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * h / w)
    ax.axis("off")
    return fig, ax


class Box:
    def __init__(self, ax, x, y, w, h, text, fill="white", fs=7, lw=0.7, ec=INK, bold_first=True):
        self.x, self.y, self.w, self.h = x, y, w, h
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fill, ec=ec, lw=lw, zorder=2))
        head, *tail = text.split("\n")
        if tail and bold_first:
            ax.text(x, y + 0.4, head, ha="center", va="bottom", fontsize=fs, fontweight="bold", zorder=3)
            ax.text(x, y + 0.2, "\n".join(tail), ha="center", va="top", fontsize=fs - 0.5, color="#333333",
                    zorder=3, linespacing=1.15)
        else:
            ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.15)

    def r(self, dy=0.0): return (self.x + self.w / 2, self.y + dy)
    def l(self, dy=0.0): return (self.x - self.w / 2, self.y + dy)
    def t(self, dx=0.0): return (self.x + dx, self.y + self.h / 2)
    def b(self, dx=0.0): return (self.x + dx, self.y - self.h / 2)


class Diamond(Box):
    def __init__(self, ax, x, y, w, h, text, fs=6.5):
        self.x, self.y, self.w, self.h = x, y, w, h
        ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                             fc="white", ec=INK, lw=0.7, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.1)


def arrow(ax, p, q, text=None, dashed=False, tx=0.0, ty=1.0, ha="center", path=None):
    """Arrow p -> q, optionally through the elbow points in `path`."""
    pts = [p, *(path or []), q]
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.7, ls="--" if dashed else "-", zorder=1)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7, shrinkA=0, shrinkB=0,
                                ls="--" if dashed else "-"))
    if text:
        mx, my = (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2
        ax.text(mx + tx, my + ty, text, fontsize=6, ha=ha, va="bottom", color="#333333", style="italic")


def group(ax, x0, y0, x1, y1, text, fill=FILL):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=fill, ec="none", zorder=0))
    ax.text(x0 + 1.0, y1 - 0.8, text, fontsize=6.5, ha="left", va="top", style="italic", color="#333333")


def fig2_opt1():
    fig, ax = canvas(W2, 2.15)
    w, h, y1, y0 = 10.8, 7.0, 21.5, 6.0
    xs = [6.3 + 12.35 * i for i in range(8)]
    group(ax, xs[0] - 6, 15.5, xs[2] + 6, 29.5, "Hardware and subject")
    group(ax, xs[3] - 6, 15.5, 99.6, 29.5, "Software: cloud instance, on data time")
    group(ax, xs[3] - 6, 0.6, 99.6, 12.0, "Data and delivery", fill="#f6f6f6")
    texts = ["Earthquake\nseismic waves", "19 stations\nCI, 100 Hz, 3-C", "SeedLink relay\nEarthScope",
             "Detect\nevery 2 s, ≥ 0.6", "Pick P\nSTA/LTA + AIC", "Locate\n≥ 3 picks, grid",
             "Quick M\nfirst 4 s of P", "Ensemble M\nCNN-GNN-Transf."]
    bs = [Box(ax, x, y1, w, h, s) for x, s in zip(xs, texts)]
    for a, b in zip(bs[:-1], bs[1:]):
        arrow(ax, a.r(), b.l())
    fcm = Box(ax, xs[6], y0, w + 1.5, h - 1, "FCM push\nprovisional, then\nconfirm / retract", fs=6.5)
    phones = Box(ax, xs[4] + 2, y0, w + 1, h - 1, "Phones\nsubscribers", fs=6.5)
    log = Box(ax, 95.0, y0, 8.6, h - 1, "Event log\nevents.jsonl", fs=6.5)
    arrow(ax, bs[6].b(), fcm.t())
    arrow(ax, bs[7].b(-4.5), fcm.r(1.5), path=[(bs[7].x - 4.5, fcm.y + 1.5)])
    arrow(ax, bs[7].b(2.25), log.t())
    arrow(ax, fcm.l(), phones.r())
    save(fig, "fig2_option1_realtime_chain")


def fig2_opt2():
    fig, ax = canvas(W2, 2.5)
    w, h = 17.0, 7.0
    group(ax, 0.4, 21.0, 99.6, 34.2, "Offline: workstation with RTX 4060 GPU")
    group(ax, 0.4, 0.6, 99.6, 12.5, "Online: Oracle Cloud ARM instance")
    top = [Box(ax, 11.0 + 26.0 * i, 26.5, w, h, s) for i, s in enumerate(
        ["USGS catalog\n+ SCEDC archive", "Dataset builder\nwindows, P picks", "Training\n5 seeds per model",
         "Replay + gate\ncalibrate, promote"])]
    for a, b in zip(top[:-1], top[1:]):
        arrow(ax, a.r(), b.l())
    shared = Box(ax, 27.0, 16.8, 32.0, 4.6, "Shared code: 18 Hz low-pass,\nP picker, detector input", fs=6.2,
                 bold_first=False)
    stream = Box(ax, 11.0, 6.5, w, h, "SeedLink stream\n19 stations")
    daemon = Box(ax, 40.0, 6.5, w, h, "Daemon\ndetect to decide")
    out = Box(ax, 72.0, 6.5, w, h, "Alerts + event log\nFCM, events.jsonl")
    arrow(ax, stream.r(), daemon.l())
    arrow(ax, daemon.r(), out.l())
    for p, q in ((top[1].b(), (top[1].x, shared.y + shared.h / 2)), (daemon.t(), (daemon.x, shared.y - shared.h / 2))):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=0.7, ls=(0, (2, 1.5)))
    arrow(ax, top[3].b(), daemon.t(6.0), path=[(top[3].x, 16.8), (daemon.x + 6.0, 16.8)])
    ax.text(70.0, 17.4, "checkpoints, thresholds", fontsize=6, ha="center", va="bottom", style="italic",
            color="#333333")
    save(fig, "fig2_option2_offline_online")


def fig2_opt3():
    s = json.loads((ROOT / "data/processed/v2/replay/bigtest/summary.json").read_text())
    rows = [("Confirmation alert", "final_push_s_after_origin_median"),
            ("Provisional alert, standard", "early_push_s_after_origin_median"),
            ("Provisional alert, fast", "fast_first_s_median")]
    fig, ax = plt.subplots(figsize=(W2, 1.55))
    for y, (name, key) in enumerate(rows):
        busy, rnd = s["busy"][key], s["random"][key]
        ax.plot([busy, rnd], [y, y], color=INK, lw=0.8, zorder=1)
        ax.scatter([busy], [y], s=26, c=INK, zorder=2)
        ax.scatter([rnd], [y], s=26, fc="white", ec=INK, lw=0.8, zorder=2)
        ax.text(rnd + 1.0, y, f"{busy:.1f} to {rnd:.1f} s", va="center", fontsize=6.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Median time after origin on 80 replayed held-out days (s); live adds 2 to 5 s of relay delay")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=5, label="60 days with an M3+ event"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5, label="20 random days")],
              loc="upper right", fontsize=6.5, handletextpad=0.2)
    save(fig, "fig2_option3_alert_latency")


def fig2_opt4():
    fig, ax = canvas(W1, 4.75)
    x0, xr, w, h, dw, dd, gap = 35.0, 83.0, 40.0, 7.5, 54.0, 15.0, 6.0
    hs = [h, dd, dd, h, dd, h, dd, h]                # box / diamond heights, top to bottom
    ys = [133.0 - hs[0] / 2]
    for h0, h1 in zip(hs[:-1], hs[1:]):
        ys.append(ys[-1] - h0 / 2 - gap - h1 / 2)
    pick = Box(ax, x0, ys[0], w, h, "New P pick\ndetector ≥ 0.6, SNR ≥ 3")
    d1 = Diamond(ax, x0, ys[1], dw, dd, "≥ 3 picks fit one\nsource (RMS ≤ 1.5 s)?")
    d2 = Diamond(ax, x0, ys[2], dw, dd, "≤ 1 nearer station\nsilent and nearest\npick ≤ 120 km?")
    conf = Box(ax, x0, ys[3], w, h, "Confirmed event\nlocated, logged")
    d3 = Diamond(ax, x0, ys[4], dw, dd, "Quick M ≥ 3.04?")
    prov = Box(ax, x0, ys[5], w, h, "Provisional alert\npushed to subscribers")
    d5 = Diamond(ax, x0, ys[6], dw, dd, "Ensemble M ≥ 3.0?")
    done = Box(ax, x0, ys[7], w, h, "Confirmation alert\nreplaces provisional")
    tent = Box(ax, xr, (ys[1] + ys[2]) / 2, 28, h + 3, "Tentative\nlogged, never\npushed", fs=6.5)
    retr = Box(ax, xr, ys[6], 28, h + 3, "Retraction\nif provisional\nwent out", fs=6.5)
    seq = [pick, d1, d2, conf, d3, prov, d5, done]
    for a, b in zip(seq[:-1], seq[1:]):
        arrow(ax, a.b(), b.t(), text="yes" if isinstance(a, Diamond) else None, tx=1.5, ty=-0.9, ha="left")
    ex = tent.x - tent.w / 2 - 3
    arrow(ax, d1.r(), tent.l(2.0), text="no", path=[(ex, d1.y), (ex, tent.y + 2.0)], ty=0.4)
    arrow(ax, d2.r(), tent.l(-2.0), text="no", path=[(ex, d2.y), (ex, tent.y - 2.0)], ty=0.4)
    arrow(ax, d5.r(), retr.l(), text="no", ty=0.4)
    lx = x0 - dw / 2 - 4
    arrow(ax, d3.l(), d5.l(), path=[(lx, d3.y), (lx, d5.y)])
    ax.text(lx - 0.8, (d3.y + d5.y) / 2, "no", rotation=90, fontsize=6, ha="right", va="center", style="italic",
            color="#333333")
    save(fig, "fig2_option4_alert_logic")


def fig2_opt5():
    fig, ax = canvas(W2, 2.05)
    w, h = 17.0, 8.5
    top = [Box(ax, 11.0 + 26.0 * i, 22.0, w, h, s) for i, s in enumerate(
        ["Live daemon\nchampion models", "Monthly data append\nnew USGS events, SCEDC",
         "Retrain challenger\nMLflow-tracked", "Replay held-out days\npaired with champion"])]
    bot = [Box(ax, 89.0 - 26.0 * i, 6.0, w, h, s) for i, s in enumerate(
        ["Promotion gate\nrules G1 to G6", "Model registry\nnew champion", "Daily server job\npull champion, drift check"])]
    for a, b in zip(top[:-1], top[1:]):
        arrow(ax, a.r(), b.l(), text="each month" if a is top[0] else None, ty=0.6)
    arrow(ax, top[3].b(), bot[0].t())
    for a, b in zip(bot[:-1], bot[1:]):
        arrow(ax, a.l(), b.r(), text="pass" if a is bot[0] else None, ty=0.6)
    arrow(ax, bot[2].l(), top[0].b(), path=[(top[0].x, bot[2].y)])
    save(fig, "fig2_option5_update_loop")


if __name__ == "__main__":
    mz = np.load(ROOT / "data/processed/v2/magnitude.npz")
    fig1_opt1(mz)
    fig1_opt5(mz)
    fig2_opt1()
    fig2_opt2()
    fig2_opt3()
    fig2_opt4()
    fig2_opt5()
