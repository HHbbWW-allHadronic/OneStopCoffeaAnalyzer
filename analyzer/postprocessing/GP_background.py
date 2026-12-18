"""OSCA postprocessor: sideband Gaussian-process background estimate of the m_bb window.

UNTESTED against OSCA (written from the patterns in detection_plots.py); the numerics live in GP_core.py,
which is tested on toys. Put both files in the postprocessing package next to detection_plots.py.

Input: one 1D histogram of the mass variable (e.g. b_dijet_mass) per dataset. Bin edges must land on the
SR/CR boundaries (the code raises otherwise). Group WITHOUT dataset_name (same rule as
DetectionCutMassProjection) so every background dataset of a pipeline lands in one group.
"""
from __future__ import annotations

import csv
import functools as ft
import json
import re
from pathlib import Path
from typing import List

import numpy as np
import hist
import matplotlib.pyplot as plt
from attrs import define, field

from analyzer.utils.structure_tools import commonDict, dictToDot, dotFormat, ItemWithMeta, addChain
from analyzer.core.results import Histogram
from analyzer.utils.querying import BasePattern
from .processors import BasePostprocessor
from .transforms.registry import TransformHistogram
from .detection_plots import sum_histograms, _hist1d_arrays, split_ext
from .GP_core import (_exp_mean, smooth_variance, predict_window, poly_ftest, scan_windows, write_datacard, bin_masks, fom_label, eigen_modes,
                      write_shape_inputs, write_shape_datacard, write_binned_datacard, write_binned_datacard_multi, out_path,
                      make_pipeline_grid)


class _EllipseSel:
    """One elliptical region of the (a, b) plane (e.g. m_3j x Won): idx is the region index of every (a, b) cell (flow bins included), k the chosen region."""
    def __init__(self, idx, k, text):
        self.idx, self.k, self.text = idx, int(k), text


def _ellipse_names(sigmas):
    sg = sorted(float(x) for x in sigmas)
    return [f"lt{sg[0]:g}s"] + [f"{a:g}to{b:g}s" for a, b in zip(sg[:-1], sg[1:])] + [f"gt{sg[-1]:g}s"]


def _ellipse_grid(h, mass_axis, ab, sr, sigmas, score_axis=None, score_cut=None):
    """Regions of the (a, b) plane from the 2D mean and covariance of the SIGNAL: the signal weights of cells with mass in sr (and score >= score_cut when h has a
    score axis) give mu and the 2x2 covariance; every cell gets the Mahalanobis radius d = sqrt((x-mu)^T C^-1 (x-mu)) at its centre and the region index
    digitize(d, sigmas) (0 = d < sigmas[0], ..., len(sigmas) = beyond the last). Flow bins (no centre) go to the outermost region.
    Returns idx (shape of the flow-inclusive (a, b) grid), mu, cov, names."""
    a_ax, b_ax = ab
    v = np.asarray(h.values(flow=True), float)
    me = np.asarray(h.axes[mass_axis].edges, float)
    mc = 0.5 * (me[1:] + me[:-1])
    uf = [1 if ax.traits.underflow else 0 for ax in h.axes]
    of = [1 if ax.traits.overflow else 0 for ax in h.axes]
    order = [mass_axis, a_ax, b_ax] + ([score_axis] if score_axis is not None else [])
    v = np.moveaxis(v, order, list(range(len(order))))
    uf_o, of_o = [uf[i] for i in order], [of[i] for i in order]
    v = v[uf_o[0]: v.shape[0] - of_o[0]]
    msel = (mc >= sr[0]) & (mc < sr[1])
    v = v[msel]
    if score_axis is not None:
        se = np.asarray(h.axes[score_axis].edges, float)
        v = v[..., uf_o[3]: v.shape[3] - of_o[3]][..., se[:-1] >= score_cut - 1e-6].sum(axis=3)
    W = np.clip(v.sum(axis=0), 0.0, None)                                    # (a_flow, b_flow)
    cen = []
    for ax_i in (a_ax, b_ax):
        e = np.asarray(h.axes[ax_i].edges, float)
        c = 0.5 * (e[1:] + e[:-1])
        cen.append(np.concatenate([[np.nan] * uf[ax_i], c, [np.nan] * of[ax_i]]))
    A, B = np.meshgrid(cen[0], cen[1], indexing="ij")
    fin = np.isfinite(A) & np.isfinite(B)
    Wf = np.where(fin, W, 0.0)
    if Wf.sum() <= 0:
        raise RuntimeError("ellipse categories: no signal in the window to define the mean and covariance")
    mu = np.array([(Wf * np.nan_to_num(A)).sum(), (Wf * np.nan_to_num(B)).sum()]) / Wf.sum()
    da, db = np.nan_to_num(A) - mu[0], np.nan_to_num(B) - mu[1]
    cov = np.array([[(Wf * da * da).sum(), (Wf * da * db).sum()], [(Wf * da * db).sum(), (Wf * db * db).sum()]]) / Wf.sum()
    ci = np.linalg.inv(cov)
    d = np.sqrt(np.clip(ci[0, 0] * da * da + 2 * ci[0, 1] * da * db + ci[1, 1] * db * db, 0.0, None))
    d = np.where(fin, d, np.inf)
    sg = sorted(float(x) for x in sigmas)
    idx = np.digitize(d, sg)
    return idx, mu, cov, _ellipse_names(sg)


def _ellipse_collapse(h, idx, nreg):
    """3D weighted hist (mass, a, b) -> 2D (mass, region) by summing the (a, b) cells of each region (flow bins of a, b included)."""
    import hist as _hist
    v = np.asarray(h.values(flow=True), float)
    w = h.variances(flow=True)
    w = v.copy() if w is None else np.asarray(w, float)
    u0, o0 = (1 if h.axes[0].traits.underflow else 0), (1 if h.axes[0].traits.overflow else 0)
    v, w = v[u0: v.shape[0] - o0], w[u0: w.shape[0] - o0]
    if v.shape[1:] != idx.shape:
        raise RuntimeError(f"ellipse categories: the (a, b) grid {v.shape[1:]} does not match the signal's {idx.shape}")
    nv = np.stack([v[:, idx == k].sum(axis=1) for k in range(nreg)], axis=1)
    nw = np.stack([w[:, idx == k].sum(axis=1) for k in range(nreg)], axis=1)
    out = _hist.Hist(h.axes[0], _hist.axis.Variable(np.arange(nreg + 1, dtype=float), name="ellipse"), storage=_hist.storage.Weight())
    out.view(flow=False)["value"] = nv
    out.view(flow=False)["variance"] = nw
    return out


def _project(h, score_cut, mass_axis, aux_axis=None, aux_range=None):
    """Summed histogram -> (values, variances, mass edges, cut text).
    1D: used as is.  2D (mass, score): the score bins whose lower edge is >= score_cut are summed.
    3D (mass, aux, score), with aux_axis and aux_range=(lo, hi): additionally the aux bins in [lo, hi) are summed
    (lo/hi on bin edges; None = open end, which also takes the under/overflow bin, so 'm_HWW >= 120' keeps everything
    above the axis range)."""
    if h.ndim == 1:
        values, variances, edges = _hist1d_arrays(h)
        return values, variances, edges, ""
    if h.ndim not in (2, 3, 4):
        raise RuntimeError(f"expected a 1D mass histogram, a 2D (mass, score) one, a 3D (mass, aux, score) one or a 4D (mass, a, b, score) one, got "
                           f"{h.ndim}D ({[a.name for a in h.axes]})")
    if score_cut is None:
        raise RuntimeError("2D/3D histogram given but score_cut is not set")
    if h.ndim == 2 and aux_axis is not None:
        raise RuntimeError("aux_axis needs a 3D (mass, aux, score) histogram")
    if h.ndim == 3 and (aux_axis is None or aux_range is None):
        raise RuntimeError("3D histogram given but hww_axis / the category range is not set")
    if h.ndim == 4 and (aux_axis is None or aux_range is None or not isinstance(aux_range[0], _EllipseSel)):
        raise RuntimeError("4D histogram given but no elliptical region (hww_ellipse) is set")
    m_ax = mass_axis
    s_ax = ({0, 1} - {m_ax}).pop() if h.ndim == 2 else (({0, 1, 2} - {m_ax, aux_axis}).pop() if h.ndim == 3 else ({0, 1, 2, 3} - {m_ax} - set(aux_axis)).pop())
    v = np.asarray(h.values(flow=True), dtype=float)
    w = h.variances(flow=True)
    w = v.copy() if w is None else np.asarray(w, dtype=float)
    under = [1 if ax.traits.underflow else 0 for ax in h.axes]          # offset of bin 0 in the flow arrays
    over = [1 if ax.traits.overflow else 0 for ax in h.axes]
    s_edges = np.asarray(h.axes[s_ax].edges, dtype=float)
    i = int(np.argmin(np.abs(s_edges - score_cut)))
    if abs(s_edges[i] - score_cut) > 1e-6:
        print(f"[GPBackgroundEstimate] score_cut {score_cut:g} is not a score-axis edge; using {s_edges[i]:g}")
    sl = [slice(None)] * h.ndim
    sl[m_ax] = slice(under[m_ax], v.shape[m_ax] - over[m_ax])                           # mass: no flow bins
    sl[s_ax] = slice(under[s_ax] + i, v.shape[s_ax] - over[s_ax])                       # score >= cut, no flow
    aux_txt = ""
    if h.ndim == 3:
        lo, hi = aux_range
        a_edges = np.asarray(h.axes[aux_axis].edges, dtype=float)
        j0 = 0 if lo is None else int(np.argmin(np.abs(a_edges - lo)))
        j1 = len(a_edges) - 1 if hi is None else int(np.argmin(np.abs(a_edges - hi)))
        for q, e in ((lo, j0), (hi, j1)):
            if q is not None and abs(a_edges[e] - q) > 1e-6:
                print(f"[GPBackgroundEstimate] category edge {q:g} is not an edge of axis {aux_axis}; using {a_edges[e]:g}")
        start = 0 if (lo is None and under[aux_axis]) else under[aux_axis] + j0        # open ends take the flow bins
        stop = v.shape[aux_axis] if (hi is None and over[aux_axis]) else under[aux_axis] + j1
        sl[aux_axis] = slice(start, stop)
        _aux_name = "nontop2b_threejet" if "nontop2b_qvg_threejet" in h.axes[aux_axis].name else h.axes[aux_axis].name   # short label so the text stays inside the plot
        aux_txt = f", {_aux_name} in [{'-inf' if lo is None else f'{a_edges[j0]:g}'}, " \
                  f"{'inf' if hi is None else f'{a_edges[j1]:g}'})"
    v, w = v[tuple(sl)], w[tuple(sl)]
    if h.ndim == 4:
        sel = aux_range[0]
        a_ax, b_ax = aux_axis
        order = [m_ax, a_ax, b_ax, s_ax]
        v, w = np.moveaxis(v, order, [0, 1, 2, 3]).sum(axis=3), np.moveaxis(w, order, [0, 1, 2, 3]).sum(axis=3)
        if v.shape[1:] != sel.idx.shape:
            raise RuntimeError(f"ellipse regions: the (a, b) grid {v.shape[1:]} does not match the signal's {sel.idx.shape}")
        m_ = sel.idx == sel.k
        return v[:, m_].sum(axis=1), w[:, m_].sum(axis=1), np.asarray(h.axes[m_ax].edges, dtype=float), f" score >= {s_edges[i]:g}, {sel.text}"
    red = tuple(sorted([s_ax] + ([aux_axis] if h.ndim == 3 else []), reverse=True))
    for ax_ in red:
        v, w = v.sum(axis=ax_), w.sum(axis=ax_)
    return v, w, np.asarray(h.axes[m_ax].edges, dtype=float), f" score >= {s_edges[i]:g}{aux_txt}"


def _plot_text(common_meta, cut_txt):
    """Annotation under 'Simulation Preliminary': pipeline and score cut on one line, and the category (the cut on the
    HWW-side mass, if any) on a line of its own below it. Only the first ', ' of cut_txt is a line break: the
    category's own interval '[120, inf)' keeps its comma."""
    return f"{common_meta.get('pipeline', '')}{cut_txt}".replace(", ", "\n", 1)


def _draw_scan_plot(sc, mass_label, min_containment):
    """Figure of merit over the (window low edge, window high edge) plane; grey = excluded by the constraints."""
    edges = sc["edges"]
    fom = np.where(sc["allowed"], sc["grids"]["fom"], np.nan)
    try:
        fig, ax = plt.subplots(figsize=(11, 9), layout="none")
    except TypeError:
        fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.78, top=0.92, bottom=0.11)   # room on the right for the colorbar label
    ax.set_facecolor("0.9")
    pm = ax.pcolormesh(edges - 0.0, edges, np.ma.masked_invalid(fom).T, shading="nearest", cmap="viridis")
    cb = fig.colorbar(pm, ax=ax, pad=0.03)
    cb.set_label("figure of merit\n" + fom_label(sc["params"]["fom"], sc["params"]["bkg_rel_unc"], mathtext=True),
                 fontsize=18, labelpad=12)
    fin = np.isfinite(sc["grids"]["fom"])
    if fin.any():                                   # zoom to the part of the plane that was scanned
        ii, jj = np.where(fin)
        pad = float(edges[1] - edges[0])
        ax.set_xlim(edges[ii.min()] - pad, edges[ii.max()] + pad)
        ax.set_ylim(edges[jj.min()] - pad, edges[jj.max()] + pad)
    cont = np.nan_to_num(sc["grids"]["containment"], nan=0.0).T
    if cont.max() > min_containment > cont.min():
        cs = ax.contour(edges, edges, cont, levels=[min_containment], colors="w", linewidths=1.5, linestyles="--")
        ax.clabel(cs, fmt=lambda v: f"{v:.0%} signal", fontsize=12)
    b = sc["best"]
    if b is not None:
        ax.plot([b["lo"]], [b["hi"]], marker="*", ms=22, color="C1", mec="k", label=f"best: {b['lo']:g}-{b['hi']:g} GeV")
        ax.legend(loc="lower right", fontsize=14)
    ax.set_xlabel(f"window low edge, {mass_label}")
    ax.set_ylabel(f"window high edge, {mass_label}")
    return fig, ax


def _neff(values, variances):
    """Effective number of MC events per bin, (sum w)^2 / sum w^2 (nan where the bin is empty)."""
    v = np.asarray(variances, float)
    return np.where(v > 0, np.asarray(values, float) ** 2 / np.where(v > 0, v, 1.0), np.nan)


def _base_axes(r, values, variances, sr, crs, mass_label, plot_range=None):
    """Shared frame: whole histogram range, filled points = control-region and window bins, open grey points =
    bins outside both (not fitted), dashed lines = control-region edges, grey box = signal region. The legend sits
    to the right of the axes; the caller adds its curves and calls _finish_legend."""
    c = r["centers"]
    w = float(c[1] - c[0])
    x_lo, x_hi = (c[0] - w / 2, c[-1] + w / 2) if plot_range is None else tuple(plot_range)
    show = (c >= x_lo) & (c <= x_hi)
    used = r["cr_mask"] | r["sr_mask"]
    err_mc = np.sqrt(variances)
    # layout="none": the CMS plot style can switch on a layout engine, and that makes subplots_adjust a no-op
    try:
        fig, ax = plt.subplots(figsize=(16, 9.5), layout="none")
    except TypeError:                      # matplotlib < 3.5 has no layout= argument
        fig, ax = plt.subplots(figsize=(16, 9.5), constrained_layout=False)
    fig.subplots_adjust(left=0.10, right=0.64, top=0.93, bottom=0.11)   # right margin holds the legend
    ax.axvspan(sr[0], sr[1], color="0.9", zorder=0, label="signal region")
    m_used, m_out = show & used, show & ~used
    ax.errorbar(c[m_used], values[m_used], err_mc[m_used], fmt="ko", ms=5, label="background MC", zorder=3)
    if m_out.any():
        ax.errorbar(c[m_out], values[m_out], err_mc[m_out], fmt="o", color="0.55", mfc="none", ms=5,
                    label="outside regions (not fitted)", zorder=3)
    for a_, b_ in crs:
        for xe in (a_, b_):
            ax.axvline(xe, color="0.35", ls="--", lw=1.4, zorder=1)
    top = np.nanmax((values + err_mc)[m_used]) if m_used.any() else 1.0     # y scale from the fitted bins only;
    bot = np.nanmin((values - err_mc)[m_used]) if m_used.any() else 0.0     # taller outside bins run off the top
    lower = max(bot - 0.1 * (top - bot), 0.0)
    ax.set_ylim(lower, top + 0.5 * (top - lower))                           # headroom for the CMS label
    ax.set_xlim(x_lo, x_hi)
    ax.set_xlabel(mass_label)
    ax.set_ylabel(r.get("_ylabel", "weighted events / bin"))
    return fig, ax


def _finish_legend(ax, text_lines):
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], color="0.35", ls="--", lw=1.4)); l.append("control region edges")
    h += [Line2D([], [], linestyle="none", marker="none")] * len(text_lines)
    l += list(text_lines)
    ax.legend(h, l, loc="upper left", bbox_to_anchor=(1.02, 1.0), ncol=1, frameon=False, fontsize=14,
              handlelength=1.8, borderaxespad=0.0)


def _nice_scale(raw):
    """Largest 1, 2 or 5 times a power of ten that does not exceed raw (1 if raw <= 1)."""
    if not raw > 1.0:
        return 1.0
    e = np.floor(np.log10(raw))
    m = raw / 10.0 ** e
    return float(max(k for k in (1, 2, 5) if k <= m) * 10.0 ** e)


def _add_signal(ax, sig):
    """Overlay the signal MC (same score cut as the background, summed over its datasets) as a step line. It is a
    reference only and is never fitted. Signal is tiny next to the background, so it is multiplied by a stated round
    factor (sig['scale']: 'auto' picks one that puts the tallest bin at about 45% of the axis height; or a number).
    Returns extra legend text lines (signal yield in the window, S/B, S/sqrt(B))."""
    edges = np.asarray(sig["edges"], float)
    vals = np.asarray(sig["vals"], float)
    centers = 0.5 * (edges[1:] + edges[:-1])
    xlo, xhi = ax.get_xlim()
    show = (centers >= xlo) & (centers <= xhi)
    smax = float(vals[show].max()) if show.any() else 0.0
    scale = sig.get("scale", "auto")
    if scale in (None, "auto"):
        f = _nice_scale(0.45 * ax.get_ylim()[1] / smax) if smax > 0 else 1.0
    else:
        f = float(scale)
    if sig.get("unit_area"):                       # shape comparison: background MC and signal both drawn with unit area in the plotted range, no scale factor
        f = 1.0
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, max(hi_, 1.5 * smax))
        label = "signal (SM ggHH, unit area, not fitted)"
    else:
        label = "signal (SM ggHH, not fitted)" if f == 1.0 else f"signal x {f:g} (SM ggHH, not fitted)"
    ax.stairs(vals * f, edges, color="C2", lw=2.4, label=label, zorder=2)
    d = sig.get("diag")
    if not d or not d["b_win"] > 0:
        return []
    return [f"signal in SR: {d['s_win']:.3g} ({d['containment']:.0%} of all signal)",
            f"MC S/B = {d['s_win'] / d['b_win']:.2g}, S/sqrt(B) = {d['s_win'] / np.sqrt(d['b_win']):.2g}"]


def _add_data(ax, data, sr):
    """Overlay data points (Poisson errors sqrt(N)). data = dict(vals, edges, blind): with blind, the bins inside the signal region
    are not drawn (they are not used for anything either: the fit only sees the control regions)."""
    edges = np.asarray(data["edges"], float)
    v = np.asarray(data["vals"], float)
    c = 0.5 * (edges[1:] + edges[:-1])
    keep = ~((c >= sr[0]) & (c < sr[1]))          # DATA IS NEVER DRAWN INSIDE THE SIGNAL REGION (not switchable)
    xlo, xhi = ax.get_xlim()
    keep &= (c >= xlo) & (c <= xhi)
    err = np.sqrt(np.clip(np.asarray(data.get("var", v), float), 0.0, None))
    lab = "data (SR blinded)"
    ax.errorbar(c[keep], v[keep], err[keep], fmt="s", color="C3", mfc="C3", ms=6, label=lab, zorder=5)
    top = (v + err)[keep].max() if keep.any() else 0.0
    lo_, hi_ = ax.get_ylim()
    if top > 0.67 * hi_:                      # keep the CMS label headroom
        ax.set_ylim(lo_, 1.5 * top)


def _draw_gp_plot(r, values, variances, sr, crs, mass_label, plot_range=None, sig=None, data=None, show_sr_fit=True, min_neff=0.0):
    """GP fit to the control regions, against the MC (and the signal MC as a reference if sig is given; data if data is given).
    show_sr_fit=True (default): the GP, fitted to the control regions only, is carried through the signal region (dashed curve, band, fit yield, SR MC yield, pull). False draws it over the control regions only."""
    fig, ax = _base_axes(r, values, variances, sr, crs, mass_label, plot_range)
    sig_lines = _add_signal(ax, sig) if sig is not None else []
    if data is not None:
        _add_data(ax, data, sr)
    cx, cm, csd = r["curve_x"], r["curve_mean"], r["curve_sd"]
    in_sr = (cx >= sr[0]) & (cx < sr[1])
    # one smooth band everywhere: the GP posterior sd of the curve (GP posterior ONLY: no jackknife inflation)
    err = csd
    show = np.ones_like(in_sr, bool) if show_sr_fit else ~in_sr
    ax.fill_between(cx, cm - err, cm + err, where=show, color="C1", alpha=0.4, label="uncertainty (GP posterior)", zorder=3)
    ax.plot(cx, np.where(in_sr, np.nan, cm), color="C1", lw=2, label="GP fit to the control regions", zorder=4)   # NaN inside the window: no line is drawn across it
    if show_sr_fit:
        ax.plot(cx[in_sr], cm[in_sr], color="C1", lw=3, ls="--", label="GP fit to the signal region", zorder=4)
    g = r["gof"]
    gof_txt = (f"CR fit: chi2/ndf = {g['chi2']:.1f}/{g['ndf']:.1f} = {g['chi2_ndf']:.2f}, p = {g['p']:.2g}"
               if g["ndf"] > 0 else f"CR fit: chi2 = {g['chi2']:.1f} (no dof left)")
    leg = [gof_txt]
    if show_sr_fit:
        leg += [f"GP fit to SR: {r['pred']:.3g} +/- {r['pred_err']:.2g}", f"SR MC: {r['obs']:.3g} +/- {r['obs_err']:.2g}", f"pull: {r['pull']:+.1f}"]
    _um = np.asarray(r["sr_mask"], bool) | np.asarray(r["cr_mask"], bool)
    _sw2 = float(np.asarray(variances)[_um].sum())
    _ne = float(np.asarray(values)[_um].sum()) ** 2 / _sw2 if _sw2 > 0 else 0.0
    leg += [f"N_eff (window + CR) = {_ne:.1f}"]
    if min_neff > 0 and _ne < min_neff:
        leg += [f"SKIPPED IN THE CARDS: N_eff < {min_neff:g}"]
    _finish_legend(ax, leg + sig_lines)
    return fig, ax


def _draw_fit_plot(r, values, variances, sr, crs, mass_label, ftr, plot_range=None, sig=None):
    """Simple sideband fits (ax+b, the F-test-selected polynomial, exponential) extrapolated through the window."""
    fig, ax = _base_axes(r, values, variances, sr, crs, mass_label, plot_range)
    sig_lines = _add_signal(ax, sig) if sig is not None else []
    xs = np.linspace(min(a_ for a_, _ in crs), max(b_ for _, b_ in crs), 200)
    d = ftr["selected_degree"]
    rows = {q["label"]: q for q in ftr["rows"]}
    lines = []
    lin = rows.get("poly deg 1 (ax+b)")
    if 1 in ftr["curves"]:
        ax.plot(xs, ftr["curves"][1](xs), color="C2", ls=":", lw=2.2, label="linear fit (ax+b)", zorder=2)
        if lin:
            lines.append(f"ax+b: {lin['pred']:.3g}, pull {lin['pull']:+.1f}")
    if d != 1:
        sel = [q for q in ftr["rows"] if q["selected"]][0]
        ax.plot(xs, ftr["curves"][d](xs), color="C0", ls="-.", lw=2.2, label=f"polynomial deg {d} (F-test)", zorder=2)
        lines.append(f"poly deg {d}: {sel['pred']:.3g}, pull {sel['pull']:+.1f}")
    if ftr["exp_curve"] is not None and "exponential" in rows:
        ax.plot(xs, ftr["exp_curve"](xs), color="C4", ls="--", lw=2.0, label="exponential", zorder=2)
        q = rows["exponential"]
        lines.append(f"exponential: {q['pred']:.3g}, pull {q['pull']:+.1f}")
    sel = [q for q in ftr["rows"] if q["selected"]][0]
    head = [f"SR MC: {r['obs']:.3g} +/- {r['obs_err']:.2g}",
            f"F-test selects degree {d}" + (f" (p={sel['F_p']:.2g} vs {d - 1})" if sel["F_p"] == sel["F_p"] else "")]
    _finish_legend(ax, head + ["fit to SR:"] + lines + sig_lines)
    return fig, ax


def _normalized_for_plot(r, values, variances, ftr, sig, plot_range):
    """Copies of everything the plots draw, divided by the background-MC area in the plotted range (y = fraction of that area per bin);
    the signal shape is drawn with unit area in the same range, so no signal scale factor is needed. Only for plotting: the fits,
    tables and cards keep the real yields (the legend S/B and S/sqrt(B) lines use the real yields too)."""
    c = r["centers"]
    w = float(c[1] - c[0])
    x_lo, x_hi = (c[0] - w / 2, c[-1] + w / 2) if plot_range is None else tuple(plot_range)
    show = (c >= x_lo) & (c <= x_hi)
    N = float(values[show].sum())
    if not N > 0:
        return r, values, variances, ftr, sig
    r2 = dict(r)
    for k in ("pred", "pred_err", "pred_err_gp", "pred_err_jk", "obs", "obs_err"):
        r2[k] = r[k] / N
    r2["curve_mean"], r2["curve_sd"] = np.asarray(r["curve_mean"]) / N, np.asarray(r["curve_sd"]) / N
    r2["_ylabel"] = "fraction of background MC area / bin"
    ftr2 = None
    if ftr is not None:
        ftr2 = dict(ftr)
        ftr2["obs"], ftr2["obs_err"] = ftr["obs"] / N, ftr["obs_err"] / N
        ftr2["rows"] = [dict(q, pred=q["pred"] / N, pred_err=q["pred_err"] / N) for q in ftr["rows"]]
        ftr2["curves"] = {d: (lambda xx, f=f: f(xx) / N) for d, f in ftr["curves"].items()}
        ftr2["exp_curve"] = (lambda xx, f=ftr["exp_curve"]: f(xx) / N) if ftr["exp_curve"] is not None else None
    sig2 = None
    if sig is not None:
        sc = np.asarray(sig["edges"], float)
        sc = 0.5 * (sc[1:] + sc[:-1])
        sv = np.asarray(sig["vals"], float)
        area = float(sv[(sc >= x_lo) & (sc <= x_hi)].sum())
        sig2 = dict(sig, vals=sv / area if area > 0 else sv, scale=1.0, unit_area=area > 0)
    return r2, values / N, variances / N ** 2, ftr2, sig2


def makeGPBackgroundEstimate(group, common_meta, output_path, background_regex, sr, crs, plot_configuration=None,
                             mass_label="m_bb [GeV]", score_cut=None, mass_axis=0, smooth_variance=True, mean_model="exp",
                             ftest_max_degree=4, plot_range=None, signal_regex=None, scan_window=False,
                             scan_cr_width=50.0, scan_min_mass=50.0, scan_max_mass=250.0, scan_min_width=20.0,
                             scan_max_width=None, scan_fom="s_over_sqrtb", min_containment=0.7, max_cr_contam=0.05,
                             bkg_rel_unc=0.2, write_card=False, card_syst=None, write_shape_card=False,
                             shape_var_frac=0.999, shape_max_modes=3, card_binned=True, plot_signal=True,
                             signal_scale="auto", make_grid=True, grid_pipelines=None, grid_ncols=2,
                             fit_cards=(), aux_axis=None, aux_range=None, category="", normalize=False,
                             data_regex=None, blind_sr=True, fit_to="mc", jackknife=False, mean_param_uncertainty=False, marginalize_hyper=False, min_neff=0.0):
    from .plots.annotations import addCMSBits
    from .plots.utils import saveFig
    from .plots.common import PlotConfiguration

    pc = plot_configuration or PlotConfiguration()
    bkg = [x for x in group if re.search(background_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not bkg:
        print(f"[GPBackgroundEstimate] skipping {output_path}: no dataset matches {background_regex!r} "
              f"[{common_meta.get('pipeline', '')}]")
        return None
    values, variances, edges, cut_txt = _project(sum_histograms(bkg), score_cut, mass_axis, aux_axis, aux_range)
    d_vals = d_vars = None                       # data (same projection); only drawn / optionally fitted, SR bins are blinded
    if data_regex:
        dat = [x for x in group if re.search(data_regex, str(x[1].get("dataset_name", ""))) is not None]
        if not dat:
            print(f"[GPBackgroundEstimate] no dataset matches data_regex {data_regex!r}: no data drawn [{common_meta.get('pipeline', '')}]")
        else:
            d_vals, d_vars, d_edges, _ = _project(sum_histograms(dat), score_cut, mass_axis, aux_axis, aux_range)
            if len(d_edges) != len(edges) or not np.allclose(d_edges, edges):
                raise RuntimeError("data and background histograms have different mass binning")
            _cc = 0.5 * (edges[1:] + edges[:-1])
            _rows = []
            for _lo, _hi in [tuple(c_) for c_ in crs]:                       # data / MC in each control region (the signal region is never looked at)
                _m = (_cc >= _lo) & (_cc < _hi)
                _rows.append(f"{_lo:g}-{_hi:g}: data {d_vals[_m].sum():.6g} / MC {values[_m].sum():.6g} = {d_vals[_m].sum() / values[_m].sum() if values[_m].sum() > 0 else float('nan'):.3f}")
            _mt = np.zeros(len(_cc), bool)
            for _lo, _hi in [tuple(c_) for c_ in crs]:
                _mt |= (_cc >= _lo) & (_cc < _hi)
            print(f"  data / MC in the control regions{(' [' + str(category) + ']') if category else ''}: " + "; ".join(_rows)
                  + f"; both CRs: data {d_vals[_mt].sum():.6g} / MC {values[_mt].sum():.6g} = {d_vals[_mt].sum() / values[_mt].sum() if values[_mt].sum() > 0 else float('nan'):.3f}")
    mc_values, mc_variances = values, variances
    if fit_to == "data":                         # fit the control regions of the DATA (Poisson errors); MC stays in the plot as a stairs reference
        if d_vals is None:
            raise RuntimeError("fit_to='data' needs data_regex to match a dataset")
        values, variances = d_vals.copy(), np.maximum(d_vars, d_vals)
        if True:                                 # never look at the data in the window (blind_sr is ignored: always blinded): the 'observed' SR numbers stay the MC ones
            _, _sm, _ = bin_masks(edges, tuple(sr), [tuple(c_) for c_ in crs])
            values[_sm], variances[_sm] = mc_values[_sm], mc_variances[_sm]
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    meta = [x.metadata for x in group]
    P = lambda kind, suffix, sub=None: out_path(stem, kind, suffix, sub)      # png/, csv/, json/, datacard/{txt,json,root}/ subfolders

    # ---- signal: diagnostics for the chosen regions, optional window scan, datacard ----
    s_vals = s_vars = None
    if signal_regex:
        sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
        if not sig:
            print(f"[GPBackgroundEstimate] no dataset matches signal_regex {signal_regex!r}: window scan, signal "
                  f"diagnostics and datacard are skipped [{common_meta.get('pipeline', '')}]")
        else:
            s_vals, s_vars, s_edges, _ = _project(sum_histograms(sig), score_cut, mass_axis, aux_axis, aux_range)
            if len(s_edges) != len(edges) or not np.allclose(s_edges, edges):
                raise RuntimeError("signal and background histograms have different mass binning")
    elif scan_window or write_card:
        print("[GPBackgroundEstimate] scan_window / write_datacard need signal_regex; both skipped")

    if scan_window and s_vals is not None:
        sc = scan_windows(edges, s_vals, values, cr_width=scan_cr_width, min_mass=scan_min_mass,
                          max_mass=scan_max_mass, min_containment=min_containment, max_cr_contam=max_cr_contam,
                          min_width=scan_min_width, max_width=scan_max_width, fom=scan_fom, bkg_rel_unc=bkg_rel_unc)
        p = sc["params"]
        print(f"\n=== window scan [{common_meta.get('pipeline', '')}]{cut_txt}: figure of merit = "
              f"{fom_label(scan_fom, bkg_rel_unc)}, containment >= "
              f"{min_containment:g}, CR signal/background <= {max_cr_contam:g}, CR width {scan_cr_width:g}; "
              f"{sc['n_allowed']} of {len(sc['rows'])} windows allowed ===")
        top = sorted([q for q in sc["rows"] if q["allowed"]], key=lambda q: -q["fom"])[:8]
        for q in top:
            print(f"    SR {q['lo']:g}-{q['hi']:g}: contain {q['containment']:.1%}  S/B {q['s_over_b']:.3g}  "
                  f"fom {q['fom']:.3g}  CR S/B {q['cr_contam']:.2g}")
        with open(P("csv", "_scan.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            cols = ["lo", "hi", "width", "signal", "background", "s_over_b", "fom", "containment", "cr_contam",
                    "cr_signal_frac", "allowed"]
            wr.writerow(cols)
            for q in sc["rows"]:
                wr.writerow([q[k] for k in cols])
        if sc["best"] is None:
            print("  no window satisfies the constraints: keeping the configured sr/crs "
                  "(lower min_containment, raise max_cr_contam, or widen scan_min_mass/scan_max_mass)")
        else:
            sr, crs = list(sc["best"]["sr"]), [list(c_) for c_ in sc["best"]["crs"]]
            print(f"  -> using SR {sr[0]:g}-{sr[1]:g}, CR {', '.join(f'{a:g}-{b:g}' for a, b in crs)}")
        from .plots.annotations import addCMSBits as _acb
        from .plots.utils import saveFig as _sf
        fig, ax = _draw_scan_plot(sc, mass_label, min_containment)
        _acb(ax, meta, extra_text=_plot_text(common_meta, cut_txt), plot_configuration=pc)
        _sf(fig, P("png", f"_scan{ext}"), extension=pc.image_type)
        plt.close(fig)

    sig_diag = None
    if s_vals is not None:
        _, sm_, cm_ = bin_masks(edges, tuple(sr), [tuple(c_) for c_ in crs])
        s_win, b_win = s_vals[sm_].sum(), values[sm_].sum()
        s_cr, b_cr = s_vals[cm_].sum(), values[cm_].sum()
        sig_diag = dict(s_win=float(s_win), s_win_err=float(np.sqrt(s_vars[sm_].sum())), b_win=float(b_win),
                        containment=float(s_win / s_vals.sum()) if s_vals.sum() > 0 else float("nan"),
                        cr_contam=float(s_cr / b_cr) if b_cr > 0 else float("nan"))
        print(f"  signal in SR: {s_win:.4g} ({sig_diag['containment']:.1%} of all signal), MC S/B in SR "
              f"{s_win / b_win if b_win > 0 else float('nan'):.3g}; signal/background in CRs {sig_diag['cr_contam']:.3g}")

    r = predict_window(edges, values, variances, tuple(sr), [tuple(c) for c in crs], jackknife=jackknife, smooth_var=smooth_variance, mean=mean_model, mean_cov=mean_param_uncertainty, marginalize_hyper=marginalize_hyper)

    print(f"\n=== GP sideband estimate [{common_meta.get('pipeline', '')}]{cut_txt}: SR {sr[0]:g}-{sr[1]:g}, "
          f"CR {', '.join(f'{a:g}-{b:g}' for a, b in crs)} ===\n"
          f"  predicted SR yield = {r['pred']:.4g} +/- {r['pred_err']:.3g}   "
          f"MC SR yield = {r['obs']:.4g} +/- {r['obs_err']:.3g}   pull = {r['pull']:+.2f}   "
          f"(sigma={r['sigma']:.3g}, ell={r['ell']:.3g} GeV)\n"
          f"  prediction error: GP {r['pred_err_gp']:.3g}" + (f", jackknife over CR bins {r['pred_err_jk']:.3g} " if jackknife else " ") +
          f"(total {r['pred_err']:.3g} = {r['pred_err'] / r['pred']:.1%})\n"
          f"  goodness of fit to the control bins: chi2 = {r['gof']['chi2']:.2f} for ndf = {r['gof']['ndf']:.2f} "
          f"(N = {r['gof']['n']} bins, 2 mean parameters, {r['gof']['edf']:.2f} effective GP parameters): "
          f"chi2/ndf = {r['gof']['chi2_ndf']:.2f}, p = {r['gof']['p']:.3g}")
    _um = r["sr_mask"] | r["cr_mask"]
    _ne_cat = float(values[_um].sum()) ** 2 / float(variances[_um].sum()) if float(variances[_um].sum()) > 0 else 0.0
    print(f"  N_eff of the background MC (window + control bands) = {_ne_cat:.2f}" + (f"   !!! BELOW min_neff {min_neff:g}: the CARDS skip this category (this plot is only drawn for reference) !!!" if min_neff > 0 and _ne_cat < min_neff else ""))
    ne = _neff(values, variances)
    print(f"  effective MC events per bin: CR median {np.nanmedian(ne[r['cr_mask']]):.1f} "
          f"(min {np.nanmin(ne[r['cr_mask']]):.1f}), SR median {np.nanmedian(ne[r['sr_mask']]):.1f}"
          f"   [smooth_variance={smooth_variance}, mean_model={mean_model}]")

    ftr = None
    if ftest_max_degree is not None and ftest_max_degree >= 0:
        try:
            ftr = poly_ftest(edges, values, variances, tuple(sr), [tuple(c_) for c_ in crs],
                             max_degree=ftest_max_degree, smooth_var=smooth_variance)
            print(f"  simple sideband fits + F-test ({ftr['n_cr']} control bins, alpha={ftr['alpha']:g}); "
                  f"MC window yield {ftr['obs']:.4g}")
            print(f"    {'fit':18s} {'npar':>4s} {'chi2/ndf':>9s} {'F':>9s} {'p(F)':>8s} {'SR pred':>11s} "
                  f"{'+/-':>9s} {'pull':>6s}")
            for q in ftr["rows"]:
                print(f"    {q['label']:18s} {q['npar']:4d} {q['chi2_ndf']:9.2f} {q['F']:9.2f} {q['F_p']:8.3f} "
                      f"{q['pred']:11.4g} {q['pred_err']:9.3g} {q['pull']:+6.2f}"
                      f"{'   <== selected by F-test' if q['selected'] else ''}")
        except Exception as e:                      # never let the extra fits kill the main plot
            print(f"  [GPBackgroundEstimate] polynomial/F-test fits skipped: {e!r}")

    with open(P("csv", "_gp.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["bin_center", "region", "mc", "mc_err", "neff", "gp_mean", "gp_err"])
        c, sm, cm = r["centers"], r["sr_mask"], r["cr_mask"]
        k = 0
        for i in range(len(c)):
            reg = "SR" if sm[i] else ("CR" if cm[i] else "other")
            gm = ge = ""
            if sm[i]:
                gm, ge = r["bin_mean"][k], np.sqrt(max(r["bin_cov"][k, k], 0.0)); k += 1
            wr.writerow([c[i], reg, values[i], np.sqrt(variances[i]), _neff(values, variances)[i], gm, ge])

    # covariance of the predicted background yields in the window bins (GP posterior + jackknife); the sum of all
    # entries is the squared total prediction error. Not including the Poisson / MC noise of the window itself.
    C = r["bin_cov_total"]
    labels = [f"{x:g}" for x in r["centers"][r["sr_mask"]]]
    with open(P("csv", "_cov.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["# covariance of window-bin background predictions (GP posterior" + (" + jackknife" if jackknife else "") + "); units = (weighted events)^2"])
        wr.writerow(["bin_center"] + labels)
        for k, lab in enumerate(labels):
            wr.writerow([lab] + [C[k, m] for m in range(len(labels))])
    print(f"  covariance: {len(labels)}x{len(labels)} window bins written to {P('csv', '_cov.csv')}; "
          f"sqrt(sum of entries) = {np.sqrt(max(C.sum(), 0.0)):.4g} (total prediction error {r['pred_err']:.4g})")
    with open(P("json", "_gof.json"), "w") as f:              # goodness of fit of the GP to the control bins
        json.dump({k: (None if (isinstance(v, float) and v != v) else v) for k, v in r["gof"].items()}, f, indent=2)
    with open(P("csv", "_mean.csv"), "w", newline="") as f:   # the matching GP mean per window bin
        wr = csv.writer(f)
        wr.writerow(["bin_center", "mean"])
        for lab, m_ in zip(labels, r["bin_mean"]):
            wr.writerow([lab, m_])

    if write_shape_card and s_vals is not None:
        idx = np.where(r["sr_mask"])[0]
        edges_w = edges[idx[0]: idx[-1] + 2]
        lam, V, got = eigen_modes(C, frac=shape_var_frac, max_modes=shape_max_modes)
        root_path = Path(P("root", "_shapes.root"))
        names = write_shape_inputs(root_path, edges_w, r["bin_mean"], s_vals[r["sr_mask"]], lam, V)
        write_shape_datacard(P("card_txt", "_shape_datacard.txt"), f"../root/{root_path.name}", names,   # relative to the card
                             comment=f"{common_meta.get('pipeline', '')}{cut_txt}; window {sr[0]:g}-{sr[1]:g} GeV; "
                                     f"{len(names)} covariance modes hold {got:.4%} of the variance; blinded")
        print(f"  shape datacard: {P('card_txt', '_shape_datacard.txt')} + {root_path.name} ({len(r['bin_mean'])} window bins, "
              f"{len(names)} mode nuisances holding {got:.4%} of the variance)")

    if ftr is not None:
        with open(P("csv", "_ftest.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["fit", "npar", "chi2", "ndf", "chi2_ndf", "gof_p", "F", "F_p", "sr_pred", "sr_pred_err",
                         "sr_mc", "pull", "selected"])
            for q in ftr["rows"]:
                wr.writerow([q["label"], q["npar"], q["chi2"], q["ndf"], q["chi2_ndf"], q["gof_p"], q["F"], q["F_p"],
                             q["pred"], q["pred_err"], ftr["obs"], q["pull"], int(q["selected"])])

    if write_card and s_vals is not None and r["pred"] > 0:
        s_rel = sig_diag["s_win_err"] / sig_diag["s_win"] if sig_diag["s_win"] > 0 else 0.0
        syst = {k: tuple(v) for k, v in (card_syst or {}).items()}
        cmt = (f"{common_meta.get('pipeline', '')}{cut_txt}; SR {sr[0]:g}-{sr[1]:g} GeV; "
               f"blinded (observation = background from the fit to the SR)\n"
               f"GP fit to control bins: chi2/ndf = {r['gof']['chi2']:.2f}/{r['gof']['ndf']:.2f}, p = {r['gof']['p']:.3g}")
        if card_binned:
            idx = np.where(r["sr_mask"])[0]
            edges_w = edges[idx[0]: idx[-1] + 2]
            lam, V, got = eigen_modes(r["bin_cov_total"], frac=shape_var_frac, max_modes=shape_max_modes)
            text = write_binned_datacard(P("card_txt", "_datacard.txt"), edges_w, r["bin_mean"], s_vals[r["sr_mask"]],
                                         s_vars[r["sr_mask"]], lam, V, extra_syst=syst, cat=category,
                                         comment=cmt + f"; {len(r['bin_mean'])} mass bins, {len(lam)} covariance modes "
                                                       f"hold {got:.4%} of the variance")
            r["_card"] = dict(name=category, edges_w=edges_w, mean=np.asarray(r["bin_mean"], float),
                              sig=np.asarray(s_vals[r["sr_mask"]], float), sig_var=np.asarray(s_vars[r["sr_mask"]], float),
                              lam=lam, V=V, extra_syst=syst, comment=cmt, sig_diag=sig_diag, sr=list(map(float, sr)),
                              crs=[list(map(float, c_)) for c_ in crs], got=float(got))
            print(f"  datacard written: {P('card_txt', '_datacard.txt')} ({len(r['bin_mean'])} bins, {len(lam)} correlated "
                  f"background modes holding {got:.4%} of the variance)")
        else:
            text = write_datacard(P("card_txt", "_datacard.txt"), sig_diag["s_win"], s_rel, r["pred"], r["pred_err"],
                                  extra_syst=syst, comment=cmt)
        with open(P("card_json", "_datacard.json"), "w") as f:
            json.dump(dict(signal=sig_diag["s_win"], signal_rel_err=s_rel, background=float(r["pred"]),
                           background_err=float(r["pred_err"]), mc_background_in_sr=float(r["obs"]),
                           sr=list(map(float, sr)), crs=[list(map(float, c_)) for c_ in crs],
                           score_cut=score_cut, containment=sig_diag["containment"], pull=float(r["pull"])), f, indent=2)
        if not card_binned:
            print(f"  datacard written: {P('card_txt', '_datacard.txt')} (signal {sig_diag['s_win']:.4g}, background "
                  f"{r['pred']:.4g}, lnN {1 + r['pred_err'] / r['pred']:.3f})")


    # ---- datacards for the simple sideband fits: same window, signal, binning and blinding as the GP card, so the
    # Combine limits are directly comparable. Each fit's parameter covariance (scaled by max(1, chi2/ndf)) is propagated
    # to the window bins and enters as correlated lnN modes, exactly like the GP + jackknife covariance. There is no
    # jackknife term here (the GP card has one), so these errors are the plain fit-parameter errors.
    if write_card and s_vals is not None and ftr is not None and fit_cards:
        sel_slug = next((q["slug"] for q in ftr["rows"] if q["selected"]), None)
        alias = {"linear": "poly1", "selected": sel_slug}
        want = []
        for k in fit_cards:
            if k == "all":
                want += [q["slug"] for q in ftr["rows"]]
            else:
                want.append(alias.get(k, k))
        want = list(dict.fromkeys(w for w in want if w))
        idx = np.where(r["sr_mask"])[0]
        edges_w = edges[idx[0]: idx[-1] + 2]
        s_rel = sig_diag["s_win_err"] / sig_diag["s_win"] if sig_diag["s_win"] > 0 else 0.0
        syst = {k: tuple(v) for k, v in (card_syst or {}).items()}
        for slug in want:
            q = next((x for x in ftr["rows"] if x["slug"] == slug), None)
            if q is None or q["bin_mean"] is None:
                print(f"  [GPBackgroundEstimate] fit card {slug!r}: no such fit (have "
                      f"{', '.join(x['slug'] for x in ftr['rows'])}); skipped")
                continue
            if not np.all(q["bin_mean"] > 0):
                print(f"  [GPBackgroundEstimate] fit card {slug}: the fit goes <= 0 in the window "
                      f"(min {q['bin_mean'].min():.3g}); skipped")
                continue
            lam_f, V_f, got_f = eigen_modes(q["bin_cov"], frac=shape_var_frac, max_modes=max(shape_max_modes, q["npar"]))
            cmt_f = (f"{common_meta.get('pipeline', '')}{cut_txt}; SR {sr[0]:g}-{sr[1]:g} GeV; "
                     f"blinded (observation = background from the fit to the SR)\n"
                     f"BASIC FIT ({q['label']}{', selected by F-test' if q['selected'] else ''}) to control bins: "
                     f"chi2/ndf = {q['chi2']:.2f}/{q['ndf']:.0f}, p = {q['gof_p']:.3g}; "
                     f"{len(r['bin_mean'])} mass bins, {len(lam_f)} covariance modes hold {got_f:.4%} of the variance")
            write_binned_datacard(P("card_txt", f"_datacard_fit_{slug}.txt"), edges_w, q["bin_mean"],
                                  s_vals[r["sr_mask"]], s_vars[r["sr_mask"]], lam_f, V_f, extra_syst=syst,
                                  comment=cmt_f, tag=f"bkg_{slug}_mode", cat=category)
            r.setdefault("_fit_cards", {})[slug] = dict(
                name=category, edges_w=edges_w, mean=np.asarray(q["bin_mean"], float),
                sig=np.asarray(s_vals[r["sr_mask"]], float), sig_var=np.asarray(s_vars[r["sr_mask"]], float),
                lam=lam_f, V=V_f, extra_syst=syst, label=q["label"], got=float(got_f), sr=list(map(float, sr)))
            with open(P("card_json", f"_datacard_fit_{slug}.json"), "w") as f:
                json.dump(dict(fit=q["label"], selected_by_ftest=bool(q["selected"]), signal=sig_diag["s_win"],
                               signal_rel_err=s_rel, background=float(q["pred"]), background_err=float(q["pred_err"]),
                               mc_background_in_sr=float(r["obs"]), sr=list(map(float, sr)),
                               crs=[list(map(float, c_)) for c_ in crs], score_cut=score_cut,
                               chi2_ndf=None if q["chi2_ndf"] != q["chi2_ndf"] else float(q["chi2_ndf"]),
                               gof_p=None if q["gof_p"] != q["gof_p"] else float(q["gof_p"]),
                               containment=sig_diag["containment"], pull=float(q["pull"]),
                               gp_background=float(r["pred"]), gp_background_err=float(r["pred_err"])), f, indent=2)
            print(f"  fit datacard written: {P('card_txt', f'_datacard_fit_{slug}.txt')} ({q['label']}: "
                  f"{q['pred']:.4g} +/- {q['pred_err']:.3g} = {q['pred_err'] / q['pred']:.1%}, {len(lam_f)} modes)")

    # signal MC as a reference next to the background (never fitted); same score cut as the background
    sig_overlay = None
    if plot_signal and s_vals is not None:
        sig_overlay = dict(vals=s_vals, edges=edges, scale=signal_scale, diag=sig_diag)

    extra_text = _plot_text(common_meta, cut_txt)
    r_p, v_p, w_p, ftr_p, sig_p = (_normalized_for_plot(r, values, variances, ftr, sig_overlay, plot_range) if normalize
                                   else (r, values, variances, ftr, sig_overlay))
    dat_p = None
    if d_vals is not None:
        N = 1.0
        if normalize:                              # same normalisation as the MC / fit curves
            cc = r["centers"]
            ww = float(cc[1] - cc[0])
            xl, xh = (cc[0] - ww / 2, cc[-1] + ww / 2) if plot_range is None else tuple(plot_range)
            N = float(values[(cc >= xl) & (cc <= xh)].sum()) or 1.0
        dat_p = dict(vals=d_vals / N, var=d_vars / N ** 2, edges=edges, blind=blind_sr)
    fig, ax = _draw_gp_plot(r_p, v_p, w_p, sr, crs, mass_label, plot_range=plot_range, sig=sig_p, data=dat_p, min_neff=min_neff)
    addCMSBits(ax, meta, extra_text=extra_text, plot_configuration=pc)
    saveFig(fig, P("png", ext, "gpr_fit"), extension=pc.image_type)
    plt.close(fig)
    if ftr is not None:                                   # separate plot for the simple fits
        fig, ax = _draw_fit_plot(r_p, v_p, w_p, sr, crs, mass_label, ftr_p, plot_range=plot_range, sig=sig_p)
        addCMSBits(ax, meta, extra_text=extra_text, plot_configuration=pc)
        saveFig(fig, P("png", f"_fits{ext}", "basic_fit"), extension=pc.image_type)
        plt.close(fig)

    # summary: the same plot from every pipeline in one figure, <root>/summary/png/<name>.png. Each pipeline's run
    # re-tiles whatever has been written so far, so the last one to finish completes the grid.
    if make_grid:
        pipe = str(common_meta.get("pipeline", ""))
        if ext.lower() != ".png" or not pipe or Path(stem).parent.name != pipe:
            print("[GPBackgroundEstimate] summary grid skipped: needs .png output in a folder named after the pipeline "
                  "(output_name = .../{pipeline}/<name>.png)")
        else:
            name, root = Path(stem).name, Path(stem).parent.parent
            for tag in ("", "_scan", "_fits"):                # the GP plot, and the scan / simple-fit plots if made
                try:
                    g = make_pipeline_grid(name + tag, root, pipelines=grid_pipelines, ncols=grid_ncols, ext=ext, png_sub={"": "gpr_fit", "_fits": "basic_fit"}.get(tag))
                    if g:
                        print(f"  summary grid: {g}")
                except Exception as e:                        # never let the summary kill the main output
                    print(f"  [GPBackgroundEstimate] summary grid for {name + tag} skipped: {e!r}")
    return r


def makeGPBackgroundCategories(group, common_meta, output_path, categories, aux_axis, **kw):
    """Run makeGPBackgroundEstimate once per category of a 3D (m_bb, aux, score) histogram, with the SAME score cut, and
    write one combined datacard.

    categories = {name: [lo, hi]} ranges of the aux axis (e.g. m_HWW): {"lowHWW": [0, 120], "highHWW": [120, None]}.
    Per category the usual outputs are written with _<name> appended to the output name (plots, csv, card). The
    combined card <output name>_combined_datacard.txt stacks the categories as independent channels: per-category
    background modes and signal-MC-stat nuisances (names carry the category), shared extra systematics (lumi, xsec).
    The datacard.json next to it lists the categories' numbers."""
    stem, ext = split_ext(output_path)
    cards = []
    failed = []
    fit_cards_by_slug = {}
    for name, rng in categories.items():
        lo, hi = (list(rng) + [None, None])[:2]
        try:
            r = makeGPBackgroundEstimate(group, common_meta, f"{stem}_{name}{ext}", aux_axis=aux_axis,
                                         aux_range=(lo, hi), category=name, **kw)
        except Exception as e:        # one bad (e.g. almost empty) slice must not kill the other categories: skipped LOUDLY, listed in the card
            failed.append(name)
            print(f"[GPBackgroundEstimate] !!! category {name} {list(rng)} FAILED and is SKIPPED ({type(e).__name__}: {str(e)[:120]}) !!!")
            continue
        if r is not None and r.get("_card") is not None:
            cards.append(r["_card"])
        if r is not None:
            for slug, fc in (r.get("_fit_cards") or {}).items():
                fit_cards_by_slug.setdefault(slug, []).append(fc)
    if len(cards) >= 2:
        comb = out_path(stem, "card_txt", "_combined_datacard.txt")
        syst = cards[0]["extra_syst"]
        cmt = (f"{common_meta.get('pipeline', '')}; categories {', '.join(c['name'] for c in cards)} (aux axis ranges "
               f"{ {k: list(v) for k, v in categories.items()} }), same classifier cut; blinded\n"
               + (f"SKIPPED categories (failed): {', '.join(failed)}\n" if failed else "")
               + "\n".join(f"{c['name']}: SR {c['sr'][0]:g}-{c['sr'][1]:g} GeV, {len(c['mean'])} bins, "
                           f"{len(c['lam'])} modes ({c['got']:.4%} of variance)" for c in cards))
        write_binned_datacard_multi(comb, cards, extra_syst=syst, comment=cmt)
        with open(out_path(stem, "card_json", "_combined_datacard.json"), "w") as f:
            json.dump(dict(categories=[dict(name=c["name"], sr=c["sr"], crs=c["crs"],
                                            signal=float(c["sig_diag"]["s_win"]),
                                            background=float(c["mean"].sum()),
                                            containment=float(c["sig_diag"]["containment"])) for c in cards]), f, indent=2)
        print(f"  combined datacard: {comb} ({len(cards)} categories, {sum(len(c['mean']) for c in cards)} bins)")
    if failed:
        print(f"[GPBackgroundEstimate] {len(failed)} of {len(categories)} categories FAILED and are not in the combined cards: {', '.join(failed)}")
    for slug, fcs in fit_cards_by_slug.items():          # combined card for each basic fit (same categories, same cut)
        if len(fcs) >= 2:
            combf = out_path(stem, "card_txt", f"_combined_datacard_fit_{slug}.txt")
            cmtf = (f"{common_meta.get('pipeline', '')}; BASIC FIT ({fcs[0]['label']}) per category "
                    f"{', '.join(c['name'] for c in fcs)}, same classifier cut; blinded")
            write_binned_datacard_multi(combf, fcs, extra_syst=fcs[0]["extra_syst"], comment=cmtf, tag=f"bkg_{slug}_mode")
            print(f"  combined fit datacard: {combf} ({len(fcs)} categories)")
    if len(cards) < 2 and kw.get("write_card"):
        print(f"[GPBackgroundEstimate] combined datacard skipped: only {len(cards)} category card(s) written "
              f"(needs signal_regex, write_datacard and both categories present)")
    return cards


@define
class GPBackgroundEstimate(BasePostprocessor):
    """
    Fit a Gaussian process to the control-region bins of a 1D mass histogram (background MC) and predict the
    blinded signal-region yield; the plot and the _gp.csv table hold prediction vs MC.

    Outputs are sorted into subfolders of the folder of output_name (put {pipeline} there, e.g.
    ".../{era.name}/{pipeline}/gp_mbb_qcd_tt_sig_ge_0p90.png"):
        png/ plots   csv/ tables   json/ goodness of fit   datacard/txt|json|root/ Combine inputs
    and, with make_grid, <folder above {pipeline}>/summary/png/<name>.png tiles the same plot from every pipeline.

    background_regex : regex on meta["dataset_name"] picking the background datasets to sum.
    sr               : [lo, hi] signal region.
    crs              : list of [lo, hi] control regions (sidebands).
    """
    output_name: str
    background_regex: str
    sr: List[float] = field(factory=lambda: [100.0, 150.0])
    crs: List[List[float]] = field(factory=lambda: [[50.0, 100.0], [150.0, 200.0]])
    mass_label: str = "m_bb [GeV]"
    score_cut: float | None = None   # only for a 2D (mass, score) histogram: keep score >= score_cut
    mass_axis: int = 0               # which axis of the 2D histogram is the mass (the other is the score)
    mean_model: str = "exp"          # prior mean for the GP: "exp" (exponential falloff) or "linear" (straight line)
    smooth_variance: bool = True     # smooth the control-bin variances (avoids a low bias when MC weights are large)
    ftest_max_degree: int = 4        # simple polynomial fits (deg 0..N) of the control bins + F-test; -1 turns it off
    plot_range: List[float] | None = None   # x range of the plot; default = the whole histogram
    # --- signal-aware options (all need signal_regex) ---
    signal_regex: str | None = None  # regex on dataset_name for the signal; adds S/B and signal-leakage diagnostics
    scan_window: bool = False        # choose sr/crs by scanning window edges (overrides sr and crs); crs sit scan_cr_width outside
    scan_cr_width: float = 50.0
    scan_min_mass: float = 50.0      # control regions are kept above this mass (QCD turn-on) ...
    scan_max_mass: float = 250.0     # ... and below this one
    scan_min_width: float = 20.0
    scan_max_width: float | None = None
    scan_fom: str = "s_over_sqrtb"   # "s_over_sqrtb" = S/sqrt(B + (bkg_rel_unc*B)^2) (plain S/sqrt(B) if bkg_rel_unc=0), or "s_over_b" = S/B
    min_containment: float = 0.7     # window must hold at least this fraction of all signal
    max_cr_contam: float = 0.05      # signal/background allowed in the control regions
    bkg_rel_unc: float = 0.2         # relative background uncertainty in the figure of merit (about the GP error)
    write_datacard: bool = False     # write <stem>_datacard.txt / .json for Combine (counting experiment, blinded)
    card_syst: dict | None = None    # extra lnN lines {name: [signal_kappa|null, background_kappa|null]}
    card_binned: bool = True         # write_datacard writes ONE text card with a Combine bin per mass bin (False: single-bin counting card)
    normalize: bool = True           # plots: y = fraction of the background-MC area in the plotted range, signal shape with unit area (no signal scale factor); yields in tables/cards are unchanged
    make_datacards: bool = False     # MASTER SWITCH: datacards now come from combine.py via the GPBackground transform, so the plots-only default writes NO
                                     # datacard / shape card / fit cards here even if write_datacard / card_fits are set in the YAML. True restores them.
    write_shape_card: bool = False   # optional extra: shape datacard + ROOT file (GP mean = template, covariance modes = shape nuisances)
    hww_axis: int | None = None      # 3D input (mass, aux, score) with categories: which axis is the aux one (e.g. m_HWW)
    hww_ellipse: list | None = None   # 2D categories from a 4D (mass, a, b, score) histogram: regions of the (a, b) plane (hww_ellipse_axes, e.g. m_3j x Won) at Mahalanobis radius < s1, s1..s2, ... > sn of the SIGNAL mean / covariance, e.g. [1, 2] -> 3 regions (ovals)
    hww_ellipse_axes: list = field(factory=lambda: [1, 2])
    hww_sigmas: list | None = None   # instead of hww_categories: categories at mean + k*sigma of the SIGNAL distribution of the aux axis, e.g. [-2, -1, 1, 2] -> 5 categories (edges snapped, printed in the log)
    hww_categories: dict | None = None   # {name: [lo, hi]} ranges of that axis, same score cut in each; hi = null is open-ended.
    # One run then writes each category's plots/cards (<output>_<name>.*) and <output>_combined_datacard.txt.
    card_fits: List[str] | None = field(factory=list)
    # which simple sideband fits also get a datacard (needs write_datacard): "linear" (ax+b), "selected" (F-test
    # winner), "exp", "poly<d>", or "all". File: datacard/txt/<name>_datacard_fit_<fit>.txt. Default: none.
    shape_var_frac: float = 0.999    # keep the fewest covariance modes holding this fraction of the variance ...
    shape_max_modes: int = 3         # ... but at most this many
    data_regex: str | None = None    # regex on dataset_name for DATA: drawn as points (Poisson errors) on the GP plot
    blind_sr: bool = True            # kept for the YAML; ignored: data inside the signal region is never drawn or used
    jackknife: bool = False          # plots/tables: add the leave-one-bin-out jackknife to the GP posterior (OFF by default, same as GPBackground)
    mean_param_uncertainty: bool = False   # plots/tables: add the (a, b) covariance of the exponential mean (OFF by default)
    marginalize_hyper: bool = False   # plots/tables: average the GP posterior over (sigma, ell) instead of using the best-fit point (see GP_core.gp_predict)
    min_neff: float = 0.0             # same threshold as the GPBackground cards: the plot still draws a category whose background MC has N_eff (window + control bands) below it, but says 'SKIPPED IN THE CARDS' on it and in the log. 0 = off.
    fit_to: str = "mc"               # "mc": fit the background MC control regions (default); "data": fit the data control regions (SR stays blinded)
    plot_signal: bool = True         # overlay the signal MC (same score cut) on the plots as a reference; never fitted
    signal_scale: float | str = "auto"   # "auto" = a round factor that puts the tallest signal bin at ~45% of the axis; or a number
    # --- summary grid across pipelines (needs output_name = .../{pipeline}/<name>.png) ---
    make_grid: bool = True           # also write <root>/summary/png/<name>.png: that plot from every pipeline, 2 columns
    grid_pipelines: List[str] | None = None   # panel order; default = every pipeline folder that has the plot, natural order
    grid_ncols: int = 2

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        pc = self.plot_configuration.makeFormatted(common_meta)
        kw = dict(
            background_regex=self.background_regex, sr=self.sr, crs=self.crs,
            plot_configuration=pc, mass_label=self.mass_label,
            score_cut=self.score_cut, mass_axis=self.mass_axis, smooth_variance=self.smooth_variance, mean_model=self.mean_model,
            ftest_max_degree=self.ftest_max_degree, plot_range=self.plot_range,
            signal_regex=self.signal_regex, scan_window=self.scan_window, scan_cr_width=self.scan_cr_width,
            scan_min_mass=self.scan_min_mass, scan_max_mass=self.scan_max_mass, scan_min_width=self.scan_min_width,
            scan_max_width=self.scan_max_width, scan_fom=self.scan_fom, min_containment=self.min_containment,
            max_cr_contam=self.max_cr_contam, bkg_rel_unc=self.bkg_rel_unc, write_card=self.write_datacard and self.make_datacards,
            card_syst=self.card_syst, write_shape_card=self.write_shape_card and self.make_datacards,
            shape_var_frac=self.shape_var_frac, shape_max_modes=self.shape_max_modes,
            card_binned=self.card_binned, plot_signal=self.plot_signal, signal_scale=self.signal_scale,
            make_grid=self.make_grid, grid_pipelines=self.grid_pipelines, grid_ncols=self.grid_ncols,
            fit_cards=tuple(self.card_fits or ()), normalize=self.normalize,
            data_regex=self.data_regex, blind_sr=self.blind_sr, fit_to=self.fit_to,
            jackknife=self.jackknife, mean_param_uncertainty=self.mean_param_uncertainty, marginalize_hyper=self.marginalize_hyper,
            min_neff=self.min_neff,
        )
        if self.hww_ellipse:
            if not self.signal_regex or self.score_cut is None:
                raise ValueError("hww_ellipse needs signal_regex and score_cut")
            cats, aux = _ellipse_categories(group, self.signal_regex, self.hww_ellipse_axes, self.mass_axis, self.score_cut, self.sr, self.hww_ellipse)
            yield ft.partial(makeGPBackgroundCategories, group, common_meta, output_path, cats, aux, **kw)
        elif self.hww_sigmas:
            if self.hww_axis is None or not self.signal_regex or self.score_cut is None:
                raise ValueError("hww_sigmas needs hww_axis, signal_regex and score_cut")
            cats = _signal_sigma_categories(group, self.signal_regex, self.hww_axis, self.mass_axis, self.score_cut, self.sr, self.hww_sigmas)
            yield ft.partial(makeGPBackgroundCategories, group, common_meta, output_path, cats, self.hww_axis, **kw)
        elif self.hww_categories:
            if self.hww_axis is None:
                raise ValueError("hww_categories needs hww_axis (which axis of the 3D histogram is the aux one)")
            yield ft.partial(makeGPBackgroundCategories, group, common_meta, output_path,
                             {str(k): v for k, v in self.hww_categories.items()}, self.hww_axis, **kw)
        else:
            yield ft.partial(makeGPBackgroundEstimate, group, common_meta, output_path, **kw)


def _ellipse_categories(group, signal_regex, ab, mass_axis, score_cut, sr, sigmas):
    """Categories for makeGPBackgroundCategories from the 4D signal histogram: {name: [_EllipseSel, None]} and the (a, b) axes."""
    sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not sig:
        raise RuntimeError("hww_ellipse needs a signal sample (signal_regex)")
    h = sum_histograms(sig)
    if h.ndim != 4:
        raise RuntimeError(f"hww_ellipse needs the 4D (mass, a, b, score) histogram, got {h.ndim}D")
    s_ax = ({0, 1, 2, 3} - {mass_axis} - set(ab)).pop()
    idx, mu, cov, names = _ellipse_grid(h, mass_axis, tuple(ab), sr, sigmas, score_axis=s_ax, score_cut=score_cut)
    sa, sb = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    print(f"[GPBackgroundEstimate] hww_ellipse {list(sigmas)}: signal mean ({mu[0]:.1f}, {mu[1]:.1f}), sigma ({sa:.1f}, {sb:.1f}), correlation {cov[0, 1] / (sa * sb):+.2f}; "
          f"signal fraction per region {[round(float(f), 3) for f in _ellipse_fractions(h, mass_axis, ab, sr, idx, len(names), s_ax, score_cut)]}")
    def _short(n):      # short axis names so the two-line label stays inside the plot
        return n.replace("nontop2b_qvg_threejet", "nontop2b_threejet").replace("Won mass (SPANet assignment)", "Won mass (SPANet)")
    an, bn = _short(h.axes[ab[0]].name), _short(h.axes[ab[1]].name)
    out = {}
    for k, nm in enumerate(names):
        out[f"ell_{nm}"] = [_EllipseSel(idx, k, f"{an} x\n{bn}: {nm.replace('lt', '< ').replace('gt', '> ').replace('to', '-').replace('s', ' sigma')}"), None]
    return out, tuple(ab)


def _ellipse_fractions(h, mass_axis, ab, sr, idx, nreg, s_ax, score_cut):
    v = np.asarray(h.values(flow=True), float)
    uf = [1 if ax.traits.underflow else 0 for ax in h.axes]
    of = [1 if ax.traits.overflow else 0 for ax in h.axes]
    order = [mass_axis, ab[0], ab[1], s_ax]
    v = np.moveaxis(v, order, [0, 1, 2, 3])
    v = v[uf[mass_axis]: v.shape[0] - of[mass_axis]]
    me = np.asarray(h.axes[mass_axis].edges, float); mc = 0.5 * (me[1:] + me[:-1])
    v = v[(mc >= sr[0]) & (mc < sr[1])]
    se = np.asarray(h.axes[s_ax].edges, float)
    v = v[..., uf[s_ax]: v.shape[3] - of[s_ax]][..., se[:-1] >= score_cut - 1e-6].sum(axis=(0, 3))
    tot = v.sum()
    return [v[idx == k].sum() / tot if tot > 0 else float("nan") for k in range(nreg)]


def _signal_sigma_categories(group, signal_regex, aux_axis, mass_axis, score_cut, sr, sigmas):
    """{name: [lo, hi]} categories of the aux axis (m_3j) at mean + k*sigma of the SIGNAL distribution (signal weights with mass in sr and score >= score_cut),
    edges snapped to bin edges, first / last category open to the axis ends (lo None / hi None are NOT used: the ends are the axis limits)."""
    sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not sig:
        raise RuntimeError("hww_sigmas needs a signal sample (signal_regex)")
    h = sum_histograms(sig)
    if h.ndim != 3:
        raise RuntimeError("hww_sigmas needs the 3D (mass, aux, score) histogram")
    s_ax = ({0, 1, 2} - {mass_axis, aux_axis}).pop()
    v = np.asarray(h.values(), float)
    me = np.asarray(h.axes[mass_axis].edges, float)
    ae = np.asarray(h.axes[aux_axis].edges, float)
    se = np.asarray(h.axes[s_ax].edges, float)
    mc = 0.5 * (me[1:] + me[:-1])
    msel = (mc >= sr[0]) & (mc < sr[1])
    ssel = se[:-1] >= score_cut - 1e-6
    v = np.moveaxis(v, [mass_axis, aux_axis, s_ax], [0, 1, 2])
    prof = np.clip(v[msel][:, :, ssel].sum(axis=(0, 2)), 0.0, None)
    ctr = 0.5 * (ae[1:] + ae[:-1])
    mu = float((prof * ctr).sum() / prof.sum()); sd = float(np.sqrt((prof * (ctr - mu) ** 2).sum() / prof.sum()))
    e = [float(ae[0])]
    for k in sorted(sigmas):
        j = int(np.argmin(np.abs(ae - (mu + k * sd))))
        if ae[0] < ae[j] < ae[-1] and ae[j] > e[-1]:
            e.append(float(ae[j]))
    e.append(float(ae[-1]))
    print(f"[GPBackgroundEstimate] hww_sigmas {list(sigmas)}: signal mean {mu:.1f}, sigma {sd:.1f} -> category edges {[float(f'{x:g}') for x in e]}")
    return {f"m3j_{int(round(a)):03d}_{int(round(b)):03d}": [a, b] for a, b in zip(e[:-1], e[1:])}


def _sigma_edges(sig_hist, sr, sigmas):
    """Category edges mean + k*sigma of the signal distribution along axis 1 (the signal weights inside the mass window sr), snapped to the nearest existing bin edge,
    first / last edge = axis ends. Returns (edges, mean, sigma)."""
    mass_edges = np.asarray(sig_hist.axes[0].edges, float)
    old = np.asarray(sig_hist.axes[1].edges, float)
    ctr = 0.5 * (old[1:] + old[:-1])
    v = np.asarray(sig_hist.values(), float)
    m = (0.5 * (mass_edges[1:] + mass_edges[:-1]) >= sr[0]) & (0.5 * (mass_edges[1:] + mass_edges[:-1]) < sr[1])
    prof = np.clip(v[m, :].sum(axis=0), 0.0, None)
    if prof.sum() <= 0:
        raise RuntimeError("category_sigmas: no signal in the window to define the mean and sigma")
    mu = float((prof * ctr).sum() / prof.sum())
    sd = float(np.sqrt((prof * (ctr - mu) ** 2).sum() / prof.sum()))
    e = [old[0]]
    for k in sorted(sigmas):
        x = mu + k * sd
        j = int(np.argmin(np.abs(old - x)))
        if old[0] < old[j] < old[-1] and old[j] > e[-1]:
            e.append(float(old[j]))
    e.append(old[-1])
    return np.array(e), mu, sd


def _merge_axis1(h, new_edges):
    """Merge the bins of axis 1 of a 2D weighted hist into the bins [e_i, e_i+1) given by new_edges (each must be an existing bin edge);
    gives non-uniform categories, e.g. fine at low m_3j and coarse at high m_3j."""
    import hist as _hist
    old = np.asarray(h.axes[1].edges, float)
    ne = np.asarray(new_edges, float)
    idx = []
    for e in ne:
        k = int(np.argmin(np.abs(old - e)))
        if abs(old[k] - e) > 1e-6:
            raise ValueError(f"category_edges: {e:g} is not a bin edge of the category axis (edges {old[0]:g}..{old[-1]:g}, step {old[1]-old[0]:g})")
        idx.append(k)
    v = np.asarray(h.values(), float)
    w = h.variances()
    w = v.copy() if w is None else np.asarray(w, float)
    nv = np.stack([v[:, a:b].sum(axis=1) for a, b in zip(idx[:-1], idx[1:])], axis=1)
    nw = np.stack([w[:, a:b].sum(axis=1) for a, b in zip(idx[:-1], idx[1:])], axis=1)
    out = _hist.Hist(h.axes[0], _hist.axis.Variable(ne, name=h.axes[1].name, label=getattr(h.axes[1], "label", None)),
                     storage=_hist.storage.Weight())
    out.view(flow=False)["value"] = nv
    out.view(flow=False)["variance"] = nw
    return out


class _VariationAliasHist(hist.Hist):
    """hist.Hist that also answers hist[{"systematic": name}] for its `variation` axis. combine.py's _handleProcessSystematics looks for an
    axis called "variation" but then indexes {"systematic": ...}; with this class that works with the UNMODIFIED combine.py."""

    def __getitem__(self, index):
        if isinstance(index, dict) and "systematic" in index and "systematic" not in self.axes.name:
            index = {("variation" if k == "systematic" else k): v for k, v in index.items()}
        return super().__getitem__(index)


@define
class GPBackground(TransformHistogram):
    """Histogram TRANSFORM: replace the MC background by a sideband (GP or exponential) estimate, per category, so that the
    ordinary CombineDatacard (combine.py) writes the datacard.

    Input (after SplitAxes / SliceAxes / MergeAxes on the score): 2D histograms (mass axis 0 = m_bb, category axis 1 = e.g. m_3j),
    per dataset. Backgrounds (background_pattern) are summed; for every bin of the category axis the m_bb control regions `crs` are
    fitted and the window `sr` is predicted. Returned:
      * ONE background item (dataset_name = background_name) on the window bins x category axis, with a `variation` axis:
        `nominal` = the prediction, plus for each covariance eigenmode k of each category c the pair
        `<tag>_<c>_mode<k>Up` / `Down` (= prediction +/- sqrt(lambda_k) v_k in that category only) -> combine.py writes them as shape
        nuisances. Categories are independent; no nuisance is shared between them.
      * every signal item (signal_pattern) cut to the same window (and zeroed in categories whose fit failed).
      * all other items unchanged.
    A category whose fit fails (e.g. an almost empty slice) is SKIPPED LOUDLY: its signal and background are set to 0 there.
    fit: "gp" (default), "mc" (no fit: the MC in the window, no nuisances = same-window reference) or "exp" (the exponential sideband fit of poly_ftest, with its parameter covariance).
    Needs the window and control regions on bin edges of the mass axis. category_rebin merges bins of the category axis first (5 GeV m_3j bins -> 25 GeV categories: 5)."""
    signal_pattern: BasePattern
    background_pattern: BasePattern
    sr: list
    crs: list
    fit: str = "gp"
    mean_model: str = "exp"
    smooth_variance: bool = True
    jackknife: bool = False           # add the leave-one-bin-out jackknife covariance to the GP posterior covariance. OFF by default: it overlaps with the GP posterior and carries refit (hyperparameter) noise; the mean-parameter term below is the principled replacement
    variance_mode: str = "mc"         # "mc": control-bin variance = sum w^2 of the MC (default, the gamma-consistent variance); "unweighted": variance = the bin content on the raw MC bins (DIAGNOSTIC; breaks the fit because the MC bins scatter far more than Poisson); "asimov": control bins replaced by the smooth exponential fit to the MC control bins, with Poisson variance = expected events, i.e. what a fit to REAL data of this yield would see
    mean_param_uncertainty: bool = False   # OFF by default: the uncertainty is the GP posterior ONLY. True adds the (a, b) covariance of the exponential mean (partly double counts the GP, and carries the control-bin MC noise)
    fit_to: str = "mc"               # "mc" (default): the sidebands of the summed MC are fitted. "data": the sidebands of the DATA (data_regex, Poisson errors, floor 1) are fitted, so the background is data-driven; the signal-region bins of the data are discarded before anything is computed (and the data items are dropped from the output), the 'MC window' numbers stay the MC ones. The datacard observation stays whatever the observation subgroup selects (empty = -1, blinded).
    data_regex: str = "^data"          # regex on dataset_name for the data (fit_to: data)
    marginalize_hyper: bool = False   # average the GP posterior over a grid of (sigma, ell) (log-uniform prior, weights exp(-nll)) instead of using the best-fit point: the error no longer collapses when sigma sits on its lower bound
    store_variance: bool = False      # False: the nominal background histogram carries variance 0, so an autoMCStats line in the card cannot count the GP uncertainty a second time (it is already in the shape nuisances). For fit: mc, True stores the MC variance per bin (sum of w^2) so autoMCStats can treat the MC statistics
    tag: str = "bkg_gp"
    background_name: str = "bkg_gp"
    background_title: str = "GP background"
    category_prefix: str = "cat"
    shape_var_frac: float = 0.999
    shape_max_modes: int = 3
    min_background: float = 0.0       # categories whose window MC background is below this are skipped
    min_neff: float = 0.0             # categories whose background MC has N_eff = (sum w)^2 / sum w^2 below this (summed over the window AND the control bands, the bins the card uses) are SKIPPED LOUDLY, for mconly and gpmc alike (signal and background set to 0 there). 0 = off. N_eff <= the raw event count, so N_eff >= 5 is stricter than the 5 raw events of significance.py. The N_eff of every category is printed in the log.
    category_edges: list | None = None   # NON-UNIFORM categories: merge axis-1 bins into [e0,e1),[e1,e2),... (must be bin edges); overrides category_rebin
    mass_rebin: int = 1              # merge this many m_bb bins (5 GeV -> 25 GeV with 5) in background, data and signal after the categories are formed (e.g. to mimic a coarse 25 GeV plane)
    category_rebin: int = 1          # merge this many bins of the category axis (axis 1) first, e.g. 5 GeV m_3j bins -> 25 GeV categories (5)
    category_ellipse: list | None = None   # 2D categories: input (mass, a, b) 3D (score already sliced and merged, e.g. m_bb x m_3j x Won): regions of the (a, b) plane at Mahalanobis radius < s1, s1..s2, ... > sn of the SIGNAL mean / covariance (signal weights in the window), e.g. [1, 2] -> 3 ovals. Overrides category_edges / category_sigmas / category_rebin.
    category_ellipse_axes: list = field(factory=lambda: [1, 2])   # which axes of the input are (a, b)
    category_sigmas: list | None = None   # categories from the SIGNAL m_3j distribution: edges at mean + k*sigma for each k in this list (e.g. [-2, -1, 1, 2] -> 5 categories: < -2s, -2s..-s, -s..+s, +s..+2s, > +2s). Mean/sigma are the signal-weighted ones in the signal window (all score-sliced m_bb bins of the window); edges are snapped to existing bin edges and the first / last category extend to the axis ends. Overrides category_edges / category_rebin.
    new_meta_fields: dict = field(factory=dict)

    def __call__(self, items):
        import hist as _hist
        sig = [x for x in items if self.signal_pattern.match(x.metadata)]
        bkg = [x for x in items if self.background_pattern.match(x.metadata)]
        rest = [x for x in items if not any(x is y for y in sig + bkg)]
        dat = []
        if self.fit_to == "data":
            dat = [x for x in rest if re.search(self.data_regex, str(x.metadata.get("dataset_name", ""))) is not None]
            if not dat:
                raise RuntimeError(f"fit_to: data but no dataset matches data_regex {self.data_regex!r}")
            rest = [x for x in rest if not any(x is y for y in dat)]      # the data (with its signal-region bins) never leaves this transform
        elif self.fit_to != "mc":
            raise ValueError(f"fit_to must be 'mc' or 'data', got {self.fit_to!r}")
        if not bkg:
            print("[GPBackground] no background matches: nothing done")
            return items
        hb = ft.reduce(lambda a, b: a + b, [x.item.histogram for x in bkg])      # plain histogram sum (sum_histograms expects the histogram wrapper items)
        cat_names, ell_idx, ell_n = None, None, 0
        if self.category_ellipse:
            if not sig:
                raise RuntimeError("category_ellipse needs the signal sample (signal_pattern) to define the mean and covariance")
            hs_ = ft.reduce(lambda a, b: a + b, [x.item.histogram for x in sig])
            if hb.ndim != 3 or hs_.ndim != 3:
                raise RuntimeError(f"category_ellipse needs 3D (mass, a, b) histograms (slice and merge the score axis first), got {hb.ndim}D / {hs_.ndim}D")
            ell_idx, _mu, _cv, cat_names = _ellipse_grid(hs_, 0, tuple(self.category_ellipse_axes), tuple(self.sr), self.category_ellipse)
            ell_n = len(cat_names)
            _sa, _sb = float(np.sqrt(_cv[0, 0])), float(np.sqrt(_cv[1, 1]))
            print(f"[GPBackground] category_ellipse {list(self.category_ellipse)}: signal mean ({_mu[0]:.1f}, {_mu[1]:.1f}), sigma ({_sa:.1f}, {_sb:.1f}), correlation {_cv[0, 1] / (_sa * _sb):+.2f}; regions {cat_names}")
            hb = _ellipse_collapse(hb, ell_idx, ell_n)
        cat_ed = self.category_edges
        if self.category_ellipse:
            cat_ed = None
        elif self.category_sigmas:
            if not sig:
                raise RuntimeError("category_sigmas needs the signal sample (signal_pattern) to define the mean and sigma")
            hs_ = ft.reduce(lambda a, b: a + b, [x.item.histogram for x in sig])
            cat_ed, _mu, _sd = _sigma_edges(hs_, tuple(self.sr), self.category_sigmas)
            print(f"[GPBackground] category_sigmas {list(self.category_sigmas)}: signal mean {_mu:.1f}, sigma {_sd:.1f} -> category edges {[float(f'{e:g}') for e in cat_ed]} (paste these into hww_categories of the plot yaml)")
        if cat_ed is not None and len(cat_ed) and hb.ndim == 2:
            hb = _merge_axis1(hb, cat_ed)
        elif self.category_rebin > 1 and hb.ndim == 2 and not self.category_ellipse:
            hb = hb[{1: _hist.rebin(self.category_rebin)}]
        if self.mass_rebin > 1 and hb.ndim == 2:
            hb = hb[{0: _hist.rebin(self.mass_rebin)}]
        if hb.ndim != 2:
            raise RuntimeError(f"GPBackground needs 2D (mass, category) histograms, got {hb.ndim}D: {[a.name for a in hb.axes]}")
        vb = np.asarray(hb.values(), float)
        wb = hb.variances()
        wb = vb.copy() if wb is None else np.asarray(wb, float)
        if self.variance_mode == "asimov":
            pass                                       # handled per category below (needs the control-bin fit)
        elif self.variance_mode == "unweighted":
            wb = np.clip(vb, 0.0, None)
        elif self.variance_mode != "mc":
            raise ValueError(f"variance_mode must be 'mc', 'unweighted' or 'asimov', got {self.variance_mode!r}")
        edges = np.asarray(hb.axes[0].edges, float)
        cat_edges = np.asarray(hb.axes[1].edges, float)
        sr, crs = tuple(self.sr), [tuple(c) for c in self.crs]
        _, sr_mask, cr_mask = bin_masks(edges, sr, crs)
        vd = wd = None
        if self.fit_to == "data":
            hd = ft.reduce(lambda a, b: a + b, [x.item.histogram for x in dat])
            if self.category_ellipse and hd.ndim == 3:
                hd = _ellipse_collapse(hd, ell_idx, ell_n)
            elif cat_ed is not None and len(cat_ed) and hd.ndim == 2:
                hd = _merge_axis1(hd, cat_ed)
            elif self.category_rebin > 1 and hd.ndim == 2:
                hd = hd[{1: _hist.rebin(self.category_rebin)}]
            if self.mass_rebin > 1 and hd.ndim == 2:
                hd = hd[{0: _hist.rebin(self.mass_rebin)}]
            if hd.ndim != 2 or len(hd.axes[0].edges) != len(edges) or not np.allclose(hd.axes[0].edges, edges) or hd.axes[1].size != hb.axes[1].size:
                raise RuntimeError("data and background histograms have different binning")
            vd = np.asarray(hd.values(), float).copy()
            wd = hd.variances()
            wd = vd.copy() if wd is None else np.asarray(wd, float).copy()
            wd = np.maximum(np.maximum(wd, vd), 1.0)                      # Poisson variance of the counts, floor 1 (empty bins)
            idx_sr_ = np.where(sr_mask)[0]
            vd[idx_sr_, :], wd[idx_sr_, :] = 0.0, 1.0                    # the signal-region data bins are discarded here: nothing downstream can use them
            print(f"[GPBackground] fit_to: data  -> sidebands of {len(dat)} data dataset(s) fitted; the {len(idx_sr_)} signal-region bins of the data were discarded")
        idx = np.where(sr_mask)[0]
        edges_w = edges[idx[0]: idx[-1] + 2]
        nw, nc = len(idx), vb.shape[1]
        names = ([f"{self.category_prefix}ell_{n_}" for n_ in cat_names] if cat_names else
                 [f"{self.category_prefix}{int(round(cat_edges[j]))}_{int(round(cat_edges[j + 1]))}" for j in range(nc)])
        mean = np.zeros((nw, nc))
        var = np.zeros((nw, nc))
        modes = {}                       # category index -> (lam, V)
        ok = np.zeros(nc, bool)
        cat_err = np.zeros(nc)           # total prediction error of each category (all window bins summed)
        print(f"[GPBackground] fit={self.fit}, fit_to={self.fit_to}, jackknife={self.jackknife}, variance_mode={self.variance_mode}, mean_param_uncertainty={self.mean_param_uncertainty}, marginalize_hyper={self.marginalize_hyper}, min_neff={self.min_neff:g}, window {sr[0]:g}-{sr[1]:g} ({nw} bins), control {crs}, {nc} categories")
        for j in range(nc):
            lab = names[j] if cat_names else f"{names[j]} [{cat_edges[j]:g}, {cat_edges[j + 1]:g})"
            try:
                hp = ""
                if vb[sr_mask, j].sum() < self.min_background:
                    raise RuntimeError(f"window MC background {vb[sr_mask, j].sum():.3g} < min_background")
                _used = sr_mask | cr_mask
                _sw, _sw2 = float(vb[_used, j].sum()), float(wb[_used, j].sum())
                neff_cat = _sw ** 2 / _sw2 if _sw2 > 0 else 0.0           # background MC only, window + control bands
                if self.min_neff > 0 and neff_cat < self.min_neff:
                    raise RuntimeError(f"N_eff of the background MC (window + control bands) {neff_cat:.2f} < min_neff {self.min_neff:g}")
                vj, wj = vb[:, j], wb[:, j]
                dm_txt = ""
                if vd is not None:
                    vj, wj = vd[:, j].copy(), wd[:, j].copy()                 # data counts in the sidebands ...
                    vj[sr_mask], wj[sr_mask] = vb[sr_mask, j], wb[sr_mask, j]  # ... and MC in the window (only for the closure numbers; the fit never sees it)
                    dm_txt = f", data/MC in CRs {vd[cr_mask, j].sum() / vb[cr_mask, j].sum() if vb[cr_mask, j].sum() > 0 else float('nan'):.3f}"
                if self.variance_mode == "asimov" and self.fit != "mc":
                    # pseudo-data: smooth exponential fit to the MC control bins, Poisson variance = expected events. The window MC stays the real MC (for the closure numbers).
                    _, _sm, _cm = bin_masks(edges, sr, crs)
                    _x = 0.5 * (edges[1:] + edges[:-1])
                    _f = _exp_mean(_x[_cm], vj[_cm], smooth_variance(_x[_cm], vj[_cm], wj[_cm]))
                    if _f is None:
                        raise RuntimeError("asimov: the control bins are not positive enough for the exponential fit")
                    vj = vj.copy(); vj[_cm] = _f(_x[_cm])
                    wj = np.clip(vj, 0.0, None)
                if self.fit == "mc":          # no fit: the MC itself in the window (closure reference with the same window / bins / categories)
                    m_ = vb[sr_mask, j].copy()
                    C_ = np.zeros((len(m_), len(m_)))
                    pred, err, chi = float(m_.sum()), float(np.sqrt(wb[sr_mask, j].sum())), float("nan")
                elif self.fit == "exp":
                    ftr = poly_ftest(edges, vj, wj, sr, crs, max_degree=1, smooth_var=self.smooth_variance)
                    row = [q for q in ftr["rows"] if q["slug"] == "exp"]
                    if not row:
                        raise RuntimeError("exponential fit failed")
                    m_, C_ = np.asarray(row[0]["bin_mean"], float), np.asarray(row[0]["bin_cov"], float)
                    pred, err, chi = row[0]["pred"], row[0]["pred_err"], row[0]["chi2_ndf"]
                else:
                    r = predict_window(edges, vj, wj, sr, crs, jackknife=self.jackknife, smooth_var=self.smooth_variance, mean=self.mean_model, mean_cov=self.mean_param_uncertainty, marginalize_hyper=self.marginalize_hyper)
                    m_, C_ = np.asarray(r["bin_mean"], float), np.asarray(r["bin_cov_total"], float)
                    pred, err, chi = r["pred"], r["pred_err"], r["gof"]["chi2_ndf"]
                    hp = f", sigma {r['sigma']:.3g} ell {r['ell']:.3g}" + (f" (marginalized: {r['sigma_eff']:.3g}, {r['ell_eff']:.3g})" if "sigma_eff" in r else "")
                if not np.all(np.isfinite(m_)) or m_.sum() <= 0:
                    raise RuntimeError("non-positive or non-finite prediction")
                if self.fit == "mc":
                    lam, V, got = np.zeros(0), np.zeros((len(m_), 0)), 1.0
                else:
                    lam, V, got = eigen_modes(C_, frac=self.shape_var_frac, max_modes=self.shape_max_modes)
                mean[:, j] = np.clip(m_, 0.0, None)
                var[:, j] = (wb[sr_mask, j].copy() if self.fit == "mc" else np.clip(np.diag(C_), 0.0, None))   # fit: mc stores the MC variance (sum of weights squared) so that an autoMCStats line can use it; fit: gp stores the GP variance (only used if store_variance: true)
                modes[j] = (lam, V)
                ok[j] = True
                cat_err[j] = float(err)
                print(f"  {lab}: prediction {pred:.4g} +/- {err:.3g} ({err / pred:.0%}), MC window {vb[sr_mask, j].sum():.4g}, "
                      f"chi2/ndf {chi:.2f}{hp}{dm_txt}, {len(lam)} modes ({got:.3%} of variance), N_eff(window+CR) {neff_cat:.1f}")
            except Exception as e:
                print(f"  !!! {lab} FAILED and is SKIPPED (signal and background set to 0 there): {type(e).__name__}: {str(e)[:100]}")
        _tot = sum(float(mean[:, j].sum()) for j in range(nc) if ok[j])
        _err = float(np.sqrt(sum(cat_err[j] ** 2 for j in range(nc) if ok[j])))     # categories are independent: errors add in quadrature
        if _tot > 0:
            print(f"[GPBackground] total background {_tot:.5g} +/- {_err:.4g} = {_err / _tot:.3%} (independent categories added in quadrature)")
        skipped = [names[j] for j in range(nc) if not ok[j]]
        if skipped:
            print(f"[GPBackground] SKIPPED categories ({len(skipped)} of {nc}): {', '.join(skipped)}")

        var_names = ["nominal"] + [f"{self.tag}_{names[j]}_mode{k + 1}{ud}"
                                   for j in range(nc) if ok[j] for k in range(len(modes[j][0])) for ud in ("Up", "Down")]
        axes = [_hist.axis.Variable(edges_w, name=hb.axes[0].name, label=getattr(hb.axes[0], "label", None)),
                hb.axes[1], _hist.axis.StrCategory(var_names, name="variation")]
        nh = _VariationAliasHist(*axes, storage=_hist.storage.Weight())
        vw = nh.view(flow=False)
        vw["value"][:, :, 0] = mean
        vw["variance"][:, :, 0] = var if self.store_variance else 0.0
        col = 1
        for j in range(nc):
            if not ok[j]:
                continue
            lam, V = modes[j]
            for k in range(len(lam)):
                d = np.sqrt(lam[k]) * V[:, k]
                up, dn = mean.copy(), mean.copy()
                up[:, j] = mean[:, j] + d
                dn[:, j] = np.maximum(mean[:, j] - d, 0.01 * mean[:, j])      # never a bin with zero expectation but data > 0
                vw["value"][:, :, col] = up
                vw["value"][:, :, col + 1] = dn
                col += 2
        meta = addChain(commonDict(bkg), {"dataset_name": self.background_name, "title": self.background_title,
                                          "gp_window": list(map(float, sr)), "gp_skipped": skipped})
        meta = addChain(meta, self.new_meta_fields)
        out = [ItemWithMeta(Histogram(name=meta.get("name"), axes=bkg[0].item.axes, histogram=nh), meta)]
        for x in sig:
            h = x.item.histogram
            if self.category_ellipse and h.ndim == 3:
                h = _ellipse_collapse(h, ell_idx, ell_n)
            elif cat_ed is not None and len(cat_ed) and h.ndim == 2:
                h = _merge_axis1(h, cat_ed)
            elif self.category_rebin > 1 and h.ndim == 2:
                h = h[{1: _hist.rebin(self.category_rebin)}]
            if self.mass_rebin > 1 and h.ndim == 2:
                h = h[{0: _hist.rebin(self.mass_rebin)}]
            if h.ndim != 2 or len(h.axes[0].edges) != len(edges) or not np.allclose(h.axes[0].edges, edges):
                raise RuntimeError("signal histogram binning differs from the background")
            sv = np.asarray(h.values(), float)[sr_mask, :]
            sw = h.variances()
            sw = sv.copy() if sw is None else np.asarray(sw, float)[sr_mask, :]
            sv, sw = sv * ok[None, :], sw * ok[None, :]
            sh = _hist.Hist(*axes[:2], storage=_hist.storage.Weight())
            sh.view(flow=False)["value"] = sv
            sh.view(flow=False)["variance"] = sw
            out.append(ItemWithMeta(Histogram(name=x.item.name, axes=x.item.axes, histogram=sh), x.metadata))
        print(f"[GPBackground] background {mean.sum():.5g}, signal {sum(float(o.item.histogram.sum().value) for o in out[1:]):.5g}, "
              f"{len(var_names) - 1} variation entries")
        return rest + out


# =====================================================================================================================
# Signal-region optimisation over the m_3j categories
# =====================================================================================================================
def _sr_scan_windows(edges, lo_range, hi_range, step, min_width, max_width, cr_widths, min_mass, max_mass):
    """Candidate (lo, hi, cr_width) on bin edges: the control regions are the two bands of width cr_width just outside the window."""
    bw = float(edges[1] - edges[0])
    out = []
    for cw in cr_widths:
        for lo in np.arange(lo_range[0], lo_range[1] + 1e-9, step):
            for hi in np.arange(hi_range[0], hi_range[1] + 1e-9, step):
                w = hi - lo
                if w < min_width - 1e-9 or (max_width is not None and w > max_width + 1e-9):
                    continue
                if lo - cw < min_mass - 1e-9 or hi + cw > max_mass + 1e-9:
                    continue
                if lo - cw < edges[0] - 1e-9 or hi + cw > edges[-1] + 1e-9:
                    continue
                out.append((float(lo), float(hi), float(cw)))
    return out


def _window_prediction(edges, v, w, sr, crs, fit, variance_mode, n_starts=2):
    """Background prediction and its total error in one window for one category. Control bins are replaced by the exponential
    fit with Poisson variance when variance_mode == 'asimov' (what a fit to real data of this yield would see)."""
    if variance_mode == "asimov":
        _, _sm, _cm = bin_masks(edges, tuple(sr), [tuple(c) for c in crs])
        x = 0.5 * (edges[1:] + edges[:-1])
        f = _exp_mean(x[_cm], v[_cm], smooth_variance(x[_cm], v[_cm], w[_cm]))
        if f is None:
            raise RuntimeError("control bins not positive enough")
        v = v.copy()
        v[_cm] = f(x[_cm])
        w = np.clip(v, 0.0, None)
    if fit == "exp":
        ftr = poly_ftest(edges, v, w, sr, crs, max_degree=1, smooth_var=True)
        row = [q for q in ftr["rows"] if q["slug"] == "exp"]
        if not row:
            raise RuntimeError("exponential fit failed")
        return float(row[0]["pred"]), float(row[0]["pred_err"])
    r = predict_window(edges, v, w, sr, crs, jackknife=False, mean_cov=False, smooth_var=True, mean="exp", n_starts=n_starts)
    return float(r["pred"]), float(r["pred_err"])


def scanSRCategories(group, common_meta, output_path, categories, aux_axis, background_regex, signal_regex, score_cut,
                     mass_axis=0, mass_label="m_bb [GeV]", sr_lo=(70.0, 130.0), sr_hi=(120.0, 190.0), step=10.0,
                     min_width=30.0, max_width=100.0, cr_widths=(50.0,), min_mass=50.0, max_mass=250.0,
                     min_containment=0.5, max_cr_contam=0.05, scan_fit="exp", variance_mode="asimov",
                     top_n_gp=5, reference_sr=(100.0, 150.0), fom_label_txt=None):
    """Scan the signal window [lo, hi] (control regions follow it) and rank the windows by the expected sensitivity

        Z^2 = sum over m_3j categories of S_c^2 / (B_c + sigma_c^2),

    B_c the predicted background in the window (exp or GP fit of the control bins), sigma_c its total error (fit parameters + control-bin
    statistics), S_c the signal MC in the window. In the S << B regime the expected limit scales as 1/Z. Also written: Z_stat (sigma = 0).
    Windows must hold at least min_containment of all signal (summed over categories) and have CR signal / CR background <= max_cr_contam.
    The top_n_gp best windows are re-evaluated with the GP (scan_fit 'exp' is the fast one used for the whole scan)."""
    bkg = [x for x in group if re.search(background_regex, str(x[1].get("dataset_name", ""))) is not None]
    sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not bkg or not sig:
        print(f"[SignalRegionScan] skipping {output_path}: background or signal not found [{common_meta.get('pipeline', '')}]")
        return None
    names, B, W, S = [], [], [], []
    edges = None
    for name, rng in categories.items():
        lo, hi = (list(rng) + [None, None])[:2]
        b, wv, e, _ = _project(sum_histograms(bkg), score_cut, mass_axis, aux_axis, (lo, hi))
        s, _, e2, _ = _project(sum_histograms(sig), score_cut, mass_axis, aux_axis, (lo, hi))
        edges = e if edges is None else edges
        names.append(name); B.append(b); W.append(wv); S.append(s)
    B, W, S = np.array(B).T, np.array(W).T, np.array(S).T          # (mass bins, categories)
    x = 0.5 * (edges[1:] + edges[:-1])
    s_tot = float(S.sum())
    cands = _sr_scan_windows(edges, sr_lo, sr_hi, step, min_width, max_width, list(cr_widths), min_mass, max_mass)
    if reference_sr is not None:
        rcw = 50.0 if 50.0 in [float(c) for c in cr_widths] else float(cr_widths[0])      # the reference is the current 100-150 window with 50 GeV bands
        ref = (float(reference_sr[0]), float(reference_sr[1]), rcw)
        if ref not in cands:
            cands = [ref] + cands
    print(f"[SignalRegionScan] {len(cands)} windows x {len(names)} categories, fit={scan_fit}, variance_mode={variance_mode}, score >= {score_cut:g} [{common_meta.get('pipeline', '')}]")

    def evaluate(win, fit):
        lo, hi, cw = win
        sr = (lo, hi)
        crs = [(lo - cw, lo), (hi, hi + cw)]
        m = (x >= lo) & (x < hi)
        cm = ((x >= lo - cw) & (x < lo)) | ((x >= hi) & (x < hi + cw))
        z2 = z2s = 0.0
        sw = bw = btot = etot2 = 0.0
        nfail = 0
        for c in range(B.shape[1]):
            try:
                p, e = _window_prediction(edges, B[:, c], W[:, c], sr, crs, fit, variance_mode)
            except Exception:
                nfail += 1
                continue
            if not np.isfinite(p) or p <= 0:
                nfail += 1
                continue
            s_c = float(S[m, c].sum())
            z2 += s_c ** 2 / (p + e ** 2)
            z2s += s_c ** 2 / p
            sw += s_c; btot += p; etot2 += e ** 2
        s_cr, b_cr = float(S[cm].sum()), float(B[cm].sum())
        return dict(lo=lo, hi=hi, width=hi - lo, cr_width=cw, signal=sw, background=btot, bkg_err=float(np.sqrt(etot2)),
                    bkg_err_frac=float(np.sqrt(etot2) / btot) if btot > 0 else float("nan"),
                    containment=sw / s_tot if s_tot > 0 else 0.0, cr_contam=s_cr / b_cr if b_cr > 0 else float("inf"),
                    z=float(np.sqrt(z2)), z_stat=float(np.sqrt(z2s)), n_failed_categories=nfail,
                    allowed=bool(s_tot > 0 and sw / s_tot >= min_containment and (b_cr > 0 and s_cr / b_cr <= max_cr_contam)), fit=fit)

    rows = [evaluate(w, scan_fit) for w in cands]
    ok = [r for r in rows if r["allowed"] and r["z"] > 0]
    ok.sort(key=lambda r: -r["z"])
    ref_row = next((r for r in rows if (r["lo"], r["hi"], r["cr_width"]) == ref), None) if reference_sr else None
    gp_rows = []
    if scan_fit != "gp" and top_n_gp > 0:
        for r in ok[:top_n_gp]:
            g = evaluate((r["lo"], r["hi"], r["cr_width"]), "gp")
            gp_rows.append(g)
        if ref_row is not None:
            gp_rows.append(evaluate((ref_row["lo"], ref_row["hi"], ref_row["cr_width"]), "gp"))
    stem, ext = split_ext(output_path)
    cols = ["lo", "hi", "width", "cr_width", "signal", "background", "bkg_err", "bkg_err_frac", "containment", "cr_contam", "z", "z_stat",
            "n_failed_categories", "allowed", "fit"]
    with open(out_path(stem, "csv", "_sr_scan.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows + gp_rows:
            wr.writerow({k: r[k] for k in cols})
    best = ok[0] if ok else None
    with open(out_path(stem, "json", "_sr_scan.json"), "w") as f:
        json.dump(dict(best=best, reference=ref_row, top=ok[:10], gp_recheck=gp_rows, score_cut=score_cut, categories=names,
                       variance_mode=variance_mode, scan_fit=scan_fit, min_containment=min_containment, max_cr_contam=max_cr_contam), f, indent=2, default=float)
    z_ref = ref_row["z"] if ref_row else None
    print(f"[SignalRegionScan] top windows by Z (relative to the reference {list(reference_sr) if reference_sr else None}: Z={z_ref if z_ref is None else round(z_ref, 4)}):")
    print("   lo   hi  CRw   signal   background  err/B     contain  Z      Z_stat  Z/Z_ref")
    for r in ok[:10]:
        zr = (r["z"] / z_ref) if z_ref else float("nan")
        print(f"  {r['lo']:4g} {r['hi']:4g} {r['cr_width']:4g} {r['signal']:8.3g} {r['background']:11.5g} {r['bkg_err_frac']:7.2%} {r['containment']:8.1%} {r['z']:.4g} {r['z_stat']:.4g} {zr:7.3f}")
    for g in gp_rows:
        print(f"  GP re-check {g['lo']:g}-{g['hi']:g}: B={g['background']:.5g} err/B={g['bkg_err_frac']:.2%} Z={g['z']:.4g} Z_stat={g['z_stat']:.4g}")
    # ---- plot: Z relative to the best allowed window, in the (low edge, high edge) plane (per CR width: the first one) ----
    if best is not None:
        cw0 = best["cr_width"]
        los = sorted({r["lo"] for r in rows if r["cr_width"] == cw0}); his = sorted({r["hi"] for r in rows if r["cr_width"] == cw0})
        M = np.full((len(his), len(los)), np.nan)
        for r in rows:
            if r["cr_width"] == cw0 and r["allowed"] and r["z"] > 0:
                M[his.index(r["hi"]), los.index(r["lo"])] = r["z"] / best["z"]
        fig, ax = plt.subplots(figsize=(10, 8))
        d = (los[1] - los[0]) if len(los) > 1 else step
        dh = (his[1] - his[0]) if len(his) > 1 else step
        pm = ax.pcolormesh(np.array(los) - d / 2 + 0, np.array(his) - dh / 2 + 0, np.ma.masked_invalid(M), shading="nearest", cmap="viridis", vmin=0.5, vmax=1.0)
        ax.set_facecolor("0.85")
        for iy, hv in enumerate(his):
            for ix, lv in enumerate(los):
                if np.isfinite(M[iy, ix]):
                    ax.text(lv, hv, f"{M[iy, ix]:.2f}", ha="center", va="center", fontsize=8, color="w" if M[iy, ix] < 0.8 else "k")
        cb = fig.colorbar(pm, ax=ax); cb.set_label("Z / Z(best)   (Z² = Σ_i S_i²/(B_i+σ_i²))")
        ax.plot([best["lo"]], [best["hi"]], marker="*", ms=20, color="C1", mec="k", label=f"best {best['lo']:g}-{best['hi']:g}")
        if ref_row is not None and ref_row["allowed"]:
            ax.plot([ref_row["lo"]], [ref_row["hi"]], marker="o", ms=11, color="w", mec="k", label=f"reference {ref_row['lo']:g}-{ref_row['hi']:g}")
        ax.legend(loc="lower right")
        ax.set_xlabel(f"window low edge, {mass_label}"); ax.set_ylabel(f"window high edge, {mass_label}")
        ax.set_title(f"SR scan, score >= {score_cut:g}, {len(names)} m_3j categories, CR width {cw0:g} GeV (grey = excluded)")
        fig.savefig(out_path(stem, "png", "_sr_scan.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    return dict(best=best, reference=ref_row, rows=rows, gp_recheck=gp_rows)


@define
class SignalRegionScan(BasePostprocessor):
    """
    Choose the signal window by sensitivity. The window [lo, hi] is scanned (the control regions follow it), the background is predicted
    in every m_3j category from its control bins (exponential fit, or the GP for the final check) and the windows are ranked by

        Z^2 = sum_categories S^2 / (B + sigma_B^2),

    which is what the expected limit scales with when S << B. Writes <output>/png/*_sr_scan.png (Z / Z_best in the lo-hi plane),
    csv/*_sr_scan.csv (every window) and json/*_sr_scan.json (best, reference and top 10), and prints the top windows.
    Use the same input / structure as the GPBackgroundEstimate category entry (3D histogram, hww_axis, hww_categories, score_cut).
    """
    output_name: str
    background_regex: str
    signal_regex: str
    hww_axis: int
    hww_categories: dict
    score_cut: float
    mass_axis: int = 0
    mass_label: str = "m_bb [GeV]"
    sr_lo: List[float] = field(factory=lambda: [70.0, 130.0])        # range of the window's low edge
    sr_hi: List[float] = field(factory=lambda: [120.0, 190.0])       # range of the window's high edge
    step: float = 10.0               # edge step in GeV (a multiple of the mass bin width)
    min_width: float = 30.0
    max_width: float | None = 100.0
    cr_widths: List[float] = field(factory=lambda: [50.0])           # width of each control band outside the window (each value is scanned)
    min_mass: float = 50.0           # control regions stay above this mass (QCD turn-on) ...
    max_mass: float = 250.0          # ... and below this one
    min_containment: float = 0.5     # the window must hold at least this fraction of the signal (summed over categories)
    max_cr_contam: float = 0.05      # signal / background allowed in the control regions
    scan_fit: str = "exp"            # fit used for the whole scan: "exp" (fast) or "gp"
    variance_mode: str = "asimov"    # "asimov" (data-like Poisson errors on the smooth fit) or "mc" (the weighted-MC variances)
    top_n_gp: int = 5                # re-evaluate the best N windows (and the reference) with the GP
    reference_sr: List[float] | None = field(factory=lambda: [100.0, 150.0])   # compared in the table and the plot

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        yield ft.partial(scanSRCategories, group, common_meta, output_path, {str(k): v for k, v in self.hww_categories.items()}, self.hww_axis,
                         self.background_regex, self.signal_regex, self.score_cut, mass_axis=self.mass_axis, mass_label=self.mass_label,
                         sr_lo=tuple(self.sr_lo), sr_hi=tuple(self.sr_hi), step=self.step, min_width=self.min_width, max_width=self.max_width,
                         cr_widths=tuple(self.cr_widths), min_mass=self.min_mass, max_mass=self.max_mass, min_containment=self.min_containment,
                         max_cr_contam=self.max_cr_contam, scan_fit=self.scan_fit, variance_mode=self.variance_mode, top_n_gp=self.top_n_gp,
                         reference_sr=tuple(self.reference_sr) if self.reference_sr else None)


# ======================================================================================================================================================
# Plane plot: how the 1D m_bb distributions come out of the 2D (m_bb x HWW) plane (or the (m_3j x Won) plane for the elliptical categories)
# ======================================================================================================================================================
def _plane_2d(h, mass_axis, aux_axis, s_ax, score_cut):
    """3D (mass, aux, score) -> (Z[mass, aux] summed over score >= score_cut, mass edges, aux edges); in-range bins only."""
    v = np.moveaxis(np.asarray(h.values(), float), [mass_axis, aux_axis, s_ax], [0, 1, 2])
    se = np.asarray(h.axes[s_ax].edges, float)
    return v[:, :, se[:-1] >= score_cut - 1e-6].sum(axis=2), np.asarray(h.axes[mass_axis].edges, float), np.asarray(h.axes[aux_axis].edges, float)


def _plane_ab(h, mass_axis, ab, s_ax, score_cut, sr):
    """4D (mass, a, b, score) -> (Z[a, b] summed over mass in sr and score >= score_cut, a edges, b edges); in-range bins only."""
    v = np.moveaxis(np.asarray(h.values(), float), [mass_axis, ab[0], ab[1], s_ax], [0, 1, 2, 3])
    me = np.asarray(h.axes[mass_axis].edges, float)
    mc = 0.5 * (me[1:] + me[:-1])
    se = np.asarray(h.axes[s_ax].edges, float)
    v = v[(mc >= sr[0]) & (mc < sr[1])][..., se[:-1] >= score_cut - 1e-6].sum(axis=(0, 3))
    return v, np.asarray(h.axes[ab[0]].edges, float), np.asarray(h.axes[ab[1]].edges, float)


def _draw_plane_rows(fig, spec, rows, sr, crs, mass_label, plot_range):
    """One small panel per category, top to bottom in the order of rows: the m_bb shape of the background MC (filled) and of the signal (green line), each scaled to its own maximum."""
    n = len(rows)
    sub = spec.subgridspec(n, 1, hspace=0.07)
    axes = []
    for k, r in enumerate(rows):
        ax = fig.add_subplot(sub[k], sharex=axes[0] if axes else None)
        axes.append(ax)
        e = np.asarray(r["edges"], float)
        c = 0.5 * (e[1:] + e[:-1])
        ax.axvspan(sr[0], sr[1], color="tab:red", alpha=0.10, lw=0)
        for lo, hi in crs:
            ax.axvspan(lo, hi, color="tab:blue", alpha=0.10, lw=0)
        mc = np.asarray(r["mc"], float)
        if mc.max() > 0:
            ax.stairs(mc / mc.max(), e, fill=True, color="0.72", lw=0)
            ax.stairs(mc / mc.max(), e, color="0.25", lw=1.2)
        sg = np.asarray(r["sig"], float)
        if sg.max() > 0:
            ax.stairs(sg / sg.max(), e, color="C2", lw=2.0)
        ax.set_ylim(0, 1.45)
        ax.set_yticks([])
        ax.text(0.012, 0.93, r["label"], transform=ax.transAxes, va="top", ha="left", fontsize=11, fontweight="bold")
        s_sr = float(sg[(c >= sr[0]) & (c < sr[1])].sum())
        b_sr = float(mc[(c >= sr[0]) & (c < sr[1])].sum())
        txt = f"S in SR {s_sr:.3g} ({r['frac']:.0%} of signal), S/B {s_sr / b_sr:.2g}" if b_sr > 0 and r.get("frac") is not None else ""
        ax.text(0.988, 0.93, txt, transform=ax.transAxes, va="top", ha="right", fontsize=9.5, color="0.2")
        if plot_range is not None:
            ax.set_xlim(*plot_range)
        if k < n - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(mass_label, fontsize=13)
    axes[0].set_title("m$_{bb}$ shape in each band (background MC filled, signal line; each scaled to its own maximum)", fontsize=11, loc="left")
    return axes


def makeHWWPlanePlot(group, common_meta, output_path, background_regex, signal_regex, score_cut, mass_axis=0, hww_axis=1, sr=(100.0, 150.0),
                     crs=((50.0, 100.0), (150.0, 200.0)), category_edges=None, hww_sigmas=None, hww_ellipse=None, hww_ellipse_axes=(1, 2),
                     plot_range=None, mass_label="m_bb [GeV]", plot_configuration=None, max_rows=14, a_label=None, b_label=None):
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from .plots.annotations import addCMSBits
    from .plots.utils import saveFig
    from .plots.common import PlotConfiguration

    pc = plot_configuration or PlotConfiguration()
    sr, crs = tuple(sr), [tuple(c_) for c_ in crs]
    bkg = [x for x in group if re.search(background_regex, str(x[1].get("dataset_name", ""))) is not None]
    sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not bkg or not sig:
        print(f"[HWWPlanePlot] skipping {output_path}: needs a background ({background_regex!r}) and a signal ({signal_regex!r}) dataset [{common_meta.get('pipeline', '')}]")
        return None
    if score_cut is None:
        raise ValueError("HWWPlanePlot needs score_cut")
    hb, hs = sum_histograms(bkg), sum_histograms(sig)
    meta = [x.metadata for x in group]
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    rows, note = [], ""

    if hb.ndim == 4:                                                         # ---- elliptical categories: the (a, b) plane, e.g. m_3j x Won ----
        if not hww_ellipse:
            raise ValueError("a 4D histogram needs hww_ellipse (the Mahalanobis radii, e.g. [1, 2])")
        ab = tuple(hww_ellipse_axes)
        s_ax = ({0, 1, 2, 3} - {mass_axis} - set(ab)).pop()
        cats, _ = _ellipse_categories(group, signal_regex, list(ab), mass_axis, score_cut, sr, hww_ellipse)
        _, mu, cov, names = _ellipse_grid(hs, mass_axis, ab, sr, hww_ellipse, score_axis=s_ax, score_cut=score_cut)
        Zb, xe, ye = _plane_ab(hb, mass_axis, ab, s_ax, score_cut, sr)
        Zs, _, _ = _plane_ab(hs, mass_axis, ab, s_ax, score_cut, sr)
        xl, yl = hb.axes[ab[0]].name, hb.axes[ab[1]].name
        s_tot = float(Zs.sum())
        for nm, (sel, _hi) in cats.items():
            vb, _, em, _ = _project(hb, score_cut, mass_axis, ab, [sel, None])
            vs, _, _, _ = _project(hs, score_cut, mass_axis, ab, [sel, None])
            cc = 0.5 * (em[1:] + em[:-1])
            lab = sel.text.split(": ", 1)[-1]
            rows.append(dict(label=lab, edges=em, mc=vb, sig=vs, frac=(float(vs[(cc >= sr[0]) & (cc < sr[1])].sum()) / s_tot if s_tot > 0 else None)))
        note = f"background and signal: m_bb in [{sr[0]:g}, {sr[1]:g}); regions at the signal's Mahalanobis radius {', '.join(f'{x:g}' for x in hww_ellipse)} sigma"
        fig = plt.figure(figsize=(17, 8.5))
        gs = fig.add_gridspec(1, 2 if len(rows) <= max_rows else 1, width_ratios=[1.1, 1] if len(rows) <= max_rows else [1], wspace=0.2, left=0.06, right=0.98 if len(rows) <= max_rows else 0.9, bottom=0.19, top=0.93)
        ax = fig.add_subplot(gs[0])
        Zp = np.where(Zb > 0, Zb, np.nan)
        pm = ax.pcolormesh(xe, ye, Zp.T, norm=LogNorm(max(np.nanmin(Zp), np.nanmax(Zp) * 1e-4), np.nanmax(Zp)), cmap="Greys", rasterized=True)
        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
        if Zs.max() > 0:
            ax.contour(xc, yc, Zs.T, levels=[0.15 * Zs.max(), 0.5 * Zs.max(), 0.85 * Zs.max()], colors="C2", linewidths=[1.0, 1.6, 2.2])
        L = np.linalg.cholesky(cov)
        t = np.linspace(0, 2 * np.pi, 400)
        for r_ in sorted(float(q) for q in hww_ellipse):
            pts = np.asarray(mu)[:, None] + r_ * (L @ np.vstack([np.cos(t), np.sin(t)]))
            ax.plot(pts[0], pts[1], color="tab:red", lw=2.0)
            j = int(np.argmax(pts[1]))
            ax.text(pts[0][j], pts[1][j], f" {r_:g}$\\sigma$", color="tab:red", fontsize=13, fontweight="bold", va="bottom", ha="center")
        ax.plot([mu[0]], [mu[1]], marker="+", color="tab:red", ms=14, mew=2.2)
        ax.set_xlabel(a_label or xl, fontsize=13); ax.set_ylabel(b_label or yl, fontsize=13)
        ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(ye[0], ye[-1])
        fig.colorbar(pm, ax=ax, pad=0.01, fraction=0.045).set_label("background MC [events / bin]", fontsize=12)
        ax.legend([Line2D([], [], color="C2", lw=1.8), Line2D([], [], color="tab:red", lw=2.0)],
                  ["signal contours (15, 50, 85% of the peak)", "category borders (signal Mahalanobis radius)"], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=10.5, frameon=False)
    elif hb.ndim == 3:                                                       # ---- 1D categories: the (m_bb, HWW) plane with horizontal cuts ----
        s_ax = ({0, 1, 2} - {mass_axis, hww_axis}).pop()
        Zb, me, ae = _plane_2d(hb, mass_axis, hww_axis, s_ax, score_cut)
        Zs, _, _ = _plane_2d(hs, mass_axis, hww_axis, s_ax, score_cut)
        mc_ = 0.5 * (me[1:] + me[:-1])
        prof = np.clip(Zs[(mc_ >= sr[0]) & (mc_ < sr[1])].sum(axis=0), 0.0, None)
        actr = 0.5 * (ae[1:] + ae[:-1])
        mu = float((prof * actr).sum() / prof.sum())
        sd = float(np.sqrt((prof * (actr - mu) ** 2).sum() / prof.sum()))
        if hww_sigmas:
            cats = _signal_sigma_categories(group, signal_regex, hww_axis, mass_axis, score_cut, sr, hww_sigmas)
            pairs = [tuple(v) for v in cats.values()]
        elif category_edges:
            e_ = [float(ae[int(np.argmin(np.abs(ae - float(x))))]) for x in category_edges]       # snapped to the axis edges, as _project does
            pairs = list(zip(e_[:-1], e_[1:]))
        else:
            raise ValueError("a 3D histogram needs category_edges or hww_sigmas")
        edges = [pairs[0][0]] + [p[1] for p in pairs]
        s_tot = float(prof.sum())
        an = hb.axes[hww_axis].name
        for lo, hi in pairs:
            vb, _, em, _ = _project(hb, score_cut, mass_axis, hww_axis, (lo, hi))
            vs, _, _, _ = _project(hs, score_cut, mass_axis, hww_axis, (lo, hi))
            cc = 0.5 * (em[1:] + em[:-1])
            rows.append(dict(label=f"m$_{{3j}}$ in [{lo:g}, {hi:g})", edges=em, mc=vb, sig=vs,
                             frac=(float(vs[(cc >= sr[0]) & (cc < sr[1])].sum()) / s_tot if s_tot > 0 else None)))
        rows = rows[::-1]                                                    # highest HWW mass on top, like the plane
        note = f"signal mean {mu:.1f} GeV, sigma {sd:.1f} GeV (signal in m_bb [{sr[0]:g}, {sr[1]:g}))"
        fig = plt.figure(figsize=(17 if len(rows) <= max_rows else 11.5, 9.5))
        gs = fig.add_gridspec(1, 2 if len(rows) <= max_rows else 1, width_ratios=[1.1, 1] if len(rows) <= max_rows else [1], wspace=0.2, left=0.06, right=0.98 if len(rows) <= max_rows else 0.9, bottom=0.19, top=0.93)
        ax = fig.add_subplot(gs[0])
        Zp = np.where(Zb > 0, Zb, np.nan)
        pm = ax.pcolormesh(me, ae, Zp.T, norm=LogNorm(max(np.nanmin(Zp), np.nanmax(Zp) * 1e-4), np.nanmax(Zp)), cmap="Greys", rasterized=True)
        if Zs.max() > 0:
            ax.contour(mc_, actr, Zs.T, levels=[0.15 * Zs.max(), 0.5 * Zs.max(), 0.85 * Zs.max()], colors="C2", linewidths=[1.0, 1.6, 2.2])
        xlo, xhi = (plot_range if plot_range is not None else (me[0], me[-1]))
        ax.axvspan(sr[0], sr[1], color="tab:red", alpha=0.12, lw=0)
        for lo, hi in crs:
            ax.axvspan(lo, hi, color="tab:blue", alpha=0.12, lw=0)
        for i, e_ in enumerate(edges):
            ax.axhline(e_, color="tab:red" if 0 < i < len(edges) - 1 else "0.4", lw=1.6 if 0 < i < len(edges) - 1 else 0.8)
            if hww_sigmas and 0 < i < len(edges) - 1 and sd > 0:
                ax.text(xhi - 2, e_, f"{(e_ - mu) / sd:+.1f}$\\sigma$", ha="right", va="bottom", fontsize=10.5, color="tab:red", fontweight="bold")
        ax.axhline(mu, color="C2", ls="--", lw=1.2)
        for (lo, hi) in pairs:
            if hi - lo >= 0.05 * (ae[-1] - ae[0]):
                ax.text(xlo + 3, 0.5 * (lo + hi), f"[{lo:g}, {hi:g})", ha="left", va="center", fontsize=9.5, color="0.1",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        ax.set_xlim(xlo, xhi); ax.set_ylim(ae[0], ae[-1])
        ax.set_xlabel(mass_label, fontsize=13); ax.set_ylabel(a_label or an, fontsize=13)
        fig.colorbar(pm, ax=ax, pad=0.01, fraction=0.045).set_label("background MC [events / bin]", fontsize=12)
        ax.legend([Line2D([], [], color="C2", lw=1.8), Line2D([], [], color="tab:red", lw=1.8), Patch(fc="tab:red", alpha=0.25), Patch(fc="tab:blue", alpha=0.25)],
                  ["signal contours (15, 50, 85% of the peak)", "category borders (cuts on the HWW mass)", f"signal region {sr[0]:g}-{sr[1]:g} GeV",
                   "control regions " + ", ".join(f"{a:g}-{b:g}" for a, b in crs)], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=10, frameon=False)
    else:
        raise RuntimeError(f"HWWPlanePlot needs a 3D (mass, aux, score) or 4D (mass, a, b, score) histogram, got {hb.ndim}D")

    if len(rows) <= max_rows:
        _draw_plane_rows(fig, gs[1], rows, sr, crs, mass_label, plot_range)
    else:
        print(f"[HWWPlanePlot] {len(rows)} categories: the per-category m_bb panels are skipped (more than {max_rows}), only the plane is drawn")
    addCMSBits(ax, meta, extra_text=f"{common_meta.get('pipeline', '')}\nscore >= {score_cut:g}", plot_configuration=pc)
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=10, color="0.3")
    path = out_path(stem, "png", ext, "plane")
    saveFig(fig, path, extension=pc.image_type)
    plt.close(fig)
    print(f"[HWWPlanePlot] {note}; {len(rows)} categories -> {path}")
    return rows


@define
class HWWPlanePlot(BasePostprocessor):
    """
    Illustration of the category cuts: the (m_bb, HWW-mass) plane of the background MC (score >= score_cut) with the signal contours, the signal / control
    regions and every cut on the HWW mass drawn as a line, next to the m_bb distribution each band gives (the 1D shapes the GP is fitted to).
    Input: the 3D (m_bb, HWW mass, score) histogram with category_edges (the GP categories) or hww_sigmas (edges at mean + k sigma of the signal);
    or the 4D (m_bb, m_3j, Won, score) histogram with hww_ellipse (the (m_3j, Won) plane with the elliptical borders). Writes <folder>/png/plane/<name>.png.
    """
    output_name: str
    background_regex: str
    signal_regex: str
    score_cut: float
    mass_axis: int = 0
    hww_axis: int = 1
    sr: List[float] = field(factory=lambda: [100.0, 150.0])
    crs: List[List[float]] = field(factory=lambda: [[50.0, 100.0], [150.0, 200.0]])
    category_edges: list | None = None
    hww_sigmas: list | None = None
    hww_ellipse: list | None = None
    hww_ellipse_axes: list = field(factory=lambda: [1, 2])
    plot_range: List[float] | None = None
    mass_label: str = "m_bb [GeV]"
    max_rows: int = 14
    a_label: str | None = "HWW 3-jet mass m$_{3j}$ [GeV]"     # y label of the (m_bb, HWW) plane; x label of the (a, b) plane
    b_label: str | None = "Won mass (SPANet) [GeV]"           # y label of the (a, b) plane

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(makeHWWPlanePlot, group, common_meta, output_path, self.background_regex, self.signal_regex, self.score_cut,
                         mass_axis=self.mass_axis, hww_axis=self.hww_axis, sr=self.sr, crs=self.crs, category_edges=self.category_edges,
                         hww_sigmas=self.hww_sigmas, hww_ellipse=self.hww_ellipse, hww_ellipse_axes=self.hww_ellipse_axes, plot_range=self.plot_range,
                         mass_label=self.mass_label, plot_configuration=pc, max_rows=self.max_rows, a_label=self.a_label, b_label=self.b_label)


# ----------------------------------------------------------------------------------------------------------------------------------
# Classifier comparison: mass shapes after the score cut (sculpting) and signal efficiency vs background efficiency (performance)
# ----------------------------------------------------------------------------------------------------------------------------------
def _flow_info(h):
    return [(1 if a.traits.underflow else 0, 1 if a.traits.overflow else 0) for a in h.axes]


def _cut_projection(h, keep_axis, score_axis, cut):
    """(values, variances, edges) along keep_axis (in-range bins) for score >= cut. Every other axis is summed INCLUDING its flow bins (m_3j and Won
    keep their overflow). cut <= 0 keeps the whole score axis (underflow too)."""
    v = np.asarray(h.values(flow=True), float)
    w = h.variances(flow=True)
    w = v.copy() if w is None else np.asarray(w, float)
    fi = _flow_info(h)
    se = np.asarray(h.axes[score_axis].edges, float)
    uf_s, of_s = fi[score_axis]
    if cut <= 0:
        keep_s = np.ones(v.shape[score_axis], bool)
    else:
        keep_s = np.zeros(v.shape[score_axis], bool)
        keep_s[uf_s: uf_s + len(se) - 1] = se[:-1] >= cut - 1e-6
        if of_s:
            keep_s[-1] = True
    sl = [slice(None)] * v.ndim
    sl[score_axis] = keep_s
    v, w = v[tuple(sl)], w[tuple(sl)]
    other = tuple(i for i in range(v.ndim) if i != keep_axis)
    v, w = v.sum(axis=other), w.sum(axis=other)
    uf, of = fi[keep_axis]
    return v[uf: v.shape[0] - of], w[uf: w.shape[0] - of], np.asarray(h.axes[keep_axis].edges, float)


def _cut_all(h, score_axis, cut):
    v = np.asarray(h.values(flow=True), float)
    fi = _flow_info(h)
    se = np.asarray(h.axes[score_axis].edges, float)
    uf_s, of_s = fi[score_axis]
    keep = np.ones(v.shape[score_axis], bool) if cut <= 0 else np.zeros(v.shape[score_axis], bool)
    if cut > 0:
        keep[uf_s: uf_s + len(se) - 1] = se[:-1] >= cut - 1e-6
        if of_s:
            keep[-1] = True
    sl = [slice(None)] * v.ndim
    sl[score_axis] = keep
    return float(v[tuple(sl)].sum())


def makeScoreCutComparison(group, common_meta, output_path, background_regex, signal_regex, classifiers, components, cuts, variable_axes, variable_labels,
                           score_axis=3, plot_configuration=None, variable_tags=None):
    import matplotlib.cm as cm
    from .plots.annotations import addCMSBits
    from .plots.utils import saveFig
    from .plots.common import PlotConfiguration

    pc = plot_configuration or PlotConfiguration()
    meta = [x.metadata for x in group]
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)

    def which(x):
        # 1) the histogram name in the item metadata; 2) only if that is missing, the score-axis label of the item's histogram (via sum_histograms, which
        # works on real OSCA items; x[0] itself is not guaranteed to be a hist.Hist)
        nm = str(x[1].get("name", ""))
        for lab, rx in classifiers.items():
            if re.search(rx, nm):
                return lab
        try:
            h = sum_histograms([x])
            txt = " ".join(str(getattr(a, "label", "") or "") + " " + str(a.name) for a in h.axes)
            txt = re.sub(r"Disc\.?\s*(\d+)\s*\((\w+)\)", r"Disc\1_\2", txt)     # axis name "Disc. 2 (sig)" -> "Disc2_sig"
        except Exception:
            return None
        for lab, rx in classifiers.items():
            if re.search(rx, txt):
                return lab
        return None

    def pick(regex, lab):
        return [x for x in group if which(x) == lab and re.search(regex, str(x[1].get("dataset_name", ""))) is not None]

    labs = list(classifiers)
    H = {}
    for lab in labs:
        bkg, sig = pick(background_regex, lab), pick(signal_regex, lab)
        if not bkg or not sig:
            print(f"[ScoreCutComparison] skipping {output_path}: classifier {lab!r} has no background ({background_regex!r}) or signal ({signal_regex!r}) histogram [{common_meta.get('pipeline', '')}]")
            print(f"    items in the group: {len(group)}; metadata keys of the first: {sorted(group[0][1]) if group else None}; names seen: {sorted({str(x[1].get('name', '?')) for x in group})[:6]}")
            return None
        H[lab] = {"bkg": sum_histograms(bkg), "sig": sum_histograms(sig),
                  **{c: sum_histograms(pick(rx, lab)) for c, rx in components.items() if pick(rx, lab)}}
    cuts = sorted(float(c) for c in cuts)
    allcuts = [0.0] + cuts
    cols = cm.viridis(np.linspace(0.0, 0.92, len(allcuts)))

    # ---- working points (signal / background efficiency at the cut values) and the ROC over every score edge ----
    rows_csv, roc = [], {}
    for lab in labs:
        h_s = H[lab]["sig"]
        s_all = _cut_all(h_s, score_axis, 0.0)
        edges = np.asarray(h_s.axes[score_axis].edges, float)
        pts = [float(e) for e in edges[:-1]]
        comp = {c: _cut_all(H[lab][c], score_axis, 0.0) for c in components if c in H[lab]}
        b_all = _cut_all(H[lab]["bkg"], score_axis, 0.0)
        roc[lab] = {"sig": np.array([_cut_all(h_s, score_axis, p) / s_all for p in pts]), "pts": pts,
                    **{c: np.array([_cut_all(H[lab][c], score_axis, p) / comp[c] for p in pts]) for c in comp},
                    "bkg": np.array([_cut_all(H[lab]["bkg"], score_axis, p) / b_all for p in pts])}
        for c_ in cuts:
            r = {"classifier": lab, "cut": c_, "signal_eff": _cut_all(h_s, score_axis, c_) / s_all,
                 "background_eff": _cut_all(H[lab]["bkg"], score_axis, c_) / b_all}
            for c in comp:
                r[f"{c}_eff"] = _cut_all(H[lab][c], score_axis, c_) / comp[c]
            rows_csv.append(r)
    # Disc-B cut with the signal efficiency closest to that of the first classifier at each cut (the score axis is coarse, so this is approximate)
    matched = []
    if len(labs) >= 2:
        a, b = labs[0], labs[1]
        for c_ in cuts:
            ea = next(r["signal_eff"] for r in rows_csv if r["classifier"] == a and r["cut"] == c_)
            j = int(np.argmin(np.abs(roc[b]["sig"] - ea)))
            matched.append({"cut_" + a: c_, "signal_eff_" + a: ea, "background_eff_" + a: next(r["background_eff"] for r in rows_csv if r["classifier"] == a and r["cut"] == c_),
                            "cut_" + b: roc[b]["pts"][j], "signal_eff_" + b: float(roc[b]["sig"][j]), "background_eff_" + b: float(roc[b]["bkg"][j])})
    pth = out_path(stem, "csv", "_working_points.csv")
    with open(pth, "w", newline="") as f:
        keys = sorted({k for r in rows_csv for k in r}, key=lambda k: (k not in ("classifier", "cut"), k))
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows_csv)
    if matched:
        with open(out_path(stem, "csv", "_matched_efficiency.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(matched[0])); wr.writeheader(); wr.writerows(matched)
    print(f"[ScoreCutComparison] working points -> {pth}")
    for r in rows_csv:
        print("  " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    for m in matched:
        print("  matched: " + ", ".join(f"{k}={v:.4g}" for k, v in m.items()))

    # ---- sculpting: background mass shape after each cut, and the ratio to the shape without a cut ----
    tags = list(variable_tags) if variable_tags else [f"axis{a}" for a in variable_axes]
    for ax_i, lab_x, tag in zip(variable_axes, variable_labels, tags):
        fig, axs = plt.subplots(2, len(labs), figsize=(8.6 * len(labs), 10.6), sharex="col", gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.06, "wspace": 0.2}, squeeze=False)
        fig.subplots_adjust(left=0.07, right=0.985, top=0.94, bottom=0.125)
        for j, lab in enumerate(labs):
            ref = None
            ymax_ = 0.0
            for c_, col in zip(allcuts, cols):
                v, w, e = _cut_projection(H[lab]["bkg"], ax_i, score_axis, c_)
                n = v.sum()
                if n <= 0:
                    continue
                sh, er = v / n, np.sqrt(np.clip(w, 0, None)) / n
                if ref is None:
                    ref = (sh, er)
                lbl = "no cut" if c_ <= 0 else f"score $\\geq$ {c_:g}"
                axs[0, j].stairs(sh, e, color=col, lw=1.6, label=lbl)
                ymax_ = max(ymax_, float(np.nanmax(sh)))
                with np.errstate(divide="ignore", invalid="ignore"):
                    r_ = np.where(ref[0] > 0, sh / ref[0], np.nan)
                    re_ = r_ * np.sqrt(np.where(sh > 0, (er / np.where(sh > 0, sh, 1)) ** 2, 0) + np.where(ref[0] > 0, (ref[1] / np.where(ref[0] > 0, ref[0], 1)) ** 2, 0))
                if c_ > 0:
                    axs[1, j].stairs(r_, e, color=col, lw=1.4, baseline=None)
                    mid = 0.5 * (e[1:] + e[:-1])
                    axs[1, j].fill_between(mid, r_ - re_, r_ + re_, color=col, alpha=0.12, step=None, lw=0)
            sv, sw, se_ = _cut_projection(H[lab]["sig"], ax_i, score_axis, 0.0)
            sc_ = 0.9 if 0.9 in cuts else (cuts[-1] if cuts else None)
            if sv.sum() > 0 and sc_ is not None:
                v9, _, _ = _cut_projection(H[lab]["sig"], ax_i, score_axis, sc_)
                if v9.sum() > 0:
                    axs[0, j].stairs(v9 / v9.sum(), se_, color="tab:red", lw=1.3, ls="--", label=f"signal, score $\\geq$ {sc_:g}")
                    ymax_ = max(ymax_, float(np.nanmax(v9 / v9.sum())))
            axs[0, j].set_ylim(0, 1.7 * ymax_ if ymax_ > 0 else 1.0)      # headroom for the CMS text and the legend
            axs[0, j].set_ylabel("background MC, area-normalised shape", fontsize=13)
            axs[0, j].legend(fontsize=11, frameon=False, loc="upper right")
            axs[1, j].axhline(1.0, color="k", lw=0.8)
            axs[1, j].set_ylim(0.0, 2.0)
            axs[1, j].set_ylabel("cut / no cut", fontsize=12)
            axs[1, j].set_xlabel(lab_x, fontsize=13)
            addCMSBits(axs[0, j], meta, extra_text=f"{lab}", plot_configuration=pc)
        fig.text(0.5, 0.012, f"{common_meta.get('pipeline', '')}; shapes normalised to unit area over the plotted range; ratio bands: statistical error, treating cut and no-cut as independent (conservative)",
                 ha="center", va="bottom", fontsize=10.5, color="0.3")
        path = out_path(stem, "png", f"_{tag}{ext}", "score_compare")
        saveFig(fig, path, extension=pc.image_type)
        plt.close(fig)
        print(f"[ScoreCutComparison] sculpting {lab_x} -> {path}")

    # ---- performance: background efficiency versus signal efficiency (every 0.05 score edge), working points marked ----
    fig, ax = plt.subplots(figsize=(9.4, 7.8))
    fig.subplots_adjust(left=0.115, right=0.97, top=0.94, bottom=0.13)
    for k, lab in enumerate(labs):
        for ci, c in enumerate([c for c in list(components) + ["bkg"] if c in roc[lab]]):
            ls = "-" if c == "bkg" else ["--", ":", "-."][ci % 3]
            ax.plot(roc[lab]["sig"], np.clip(roc[lab][c], 1e-9, None), ls=ls, color=f"C{k}", lw=2 if c == "bkg" else 1.3,
                    label=f"{lab}, {'all background' if c == 'bkg' else c}")
        for c_ in cuts:
            j = roc[lab]["pts"].index(min(roc[lab]["pts"], key=lambda p: abs(p - c_)))
            ax.plot(roc[lab]["sig"][j], max(roc[lab]["bkg"][j], 1e-9), "o", color=f"C{k}", ms=6)
            # the labels sit on the empty side of their own curve: above-left for the first classifier, below-right for the others (the curves rise to the right), on a white box
            up = (k == 0)
            ax.annotate(f"$\\geq${c_:g}", (roc[lab]["sig"][j], max(roc[lab]["bkg"][j], 1e-9)), textcoords="offset points", xytext=(-8, 9) if up else (8, -9),
                        ha="right" if up else "left", va="bottom" if up else "top", fontsize=11.5, color=f"C{k}", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_yscale("log"); ax.set_xlim(0, 1.02); ax.set_ylim(7e-4, 4.0)
    ax.set_xlabel("signal efficiency", fontsize=14); ax.set_ylabel("background efficiency (lower = better)", fontsize=14)
    ax.legend(fontsize=11, frameon=False, loc="lower right")
    addCMSBits(ax, meta, extra_text="classifier comparison", plot_configuration=pc)
    fig.text(0.5, 0.012, f"{common_meta.get('pipeline', '')}; markers: score cut values", ha="center", va="bottom", fontsize=10.5, color="0.3")
    path = out_path(stem, "png", f"_performance{ext}", "score_compare")
    saveFig(fig, path, extension=pc.image_type)
    plt.close(fig)
    print(f"[ScoreCutComparison] performance -> {path}")
    return rows_csv


@define
class ScoreCutComparison(BasePostprocessor):
    """
    Compare classifier outputs: (1) the background mass shapes after cutting on each classifier's signal score (area-normalised, with the ratio to the
    no-cut shape: this is the sculpting check), and (2) background efficiency versus signal efficiency (performance), with the efficiencies at the cut
    values written to csv, plus the Disc2 cut whose signal efficiency is closest to each Disc1 cut ("matched working points").
    Input: the 4D (m_bb, m_3j, Won, score) histograms of the classifiers in ONE group (group WITHOUT name, select name with a regex).
    MC only: background_regex / signal_regex pick the datasets; data are never used. Writes <folder>/png/score_compare/*, <folder>/csv/*.
    """
    output_name: str
    background_regex: str
    signal_regex: str
    classifiers: dict = field(factory=lambda: {"Disc1": "Disc1_sig", "Disc2": "Disc2_sig"})   # label -> regex on the histogram name
    components: dict = field(factory=lambda: {"QCD": "(?i)^qcd", "ttbar": "(?i)^tt_"})        # background parts for the performance curves
    cuts: list = field(factory=lambda: [0.5, 0.7, 0.9, 0.95])
    variable_axes: list = field(factory=lambda: [0, 1, 2])
    variable_labels: list = field(factory=lambda: ["m(bb) [GeV]", "HWW 3-jet mass m$_{3j}$ [GeV]", "Won mass (SPANet) [GeV]"])
    variable_tags: list = field(factory=lambda: ["mbb", "m3j", "won"])     # file name suffix of each variable
    score_axis: int = 3

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(makeScoreCutComparison, group, common_meta, output_path, self.background_regex, self.signal_regex, dict(self.classifiers),
                         dict(self.components), list(self.cuts), list(self.variable_axes), list(self.variable_labels), score_axis=self.score_axis,
                         plot_configuration=pc, variable_tags=list(self.variable_tags))


# ----------------------------------------------------------------------------------------------------------------------------------
# Noise test: does the GP fit respond to the statistical uncertainty of the bins? Same data, same code, only the per-bin noise changes.
# ----------------------------------------------------------------------------------------------------------------------------------
def makeGPNoiseTest(group, common_meta, output_path, background_regex, score_cut, mass_axis=0, hww_axis=None, hww_categories=None,
                    sr=(100.0, 150.0), crs=((50.0, 100.0), (150.0, 200.0)), noise_rel=(1e-3,), variance_scales=(100.0,), plot_range=None,
                    mass_label="m_bb [GeV]", smooth_var=True, mean_model="exp", plot_configuration=None):
    from .GP_core import smooth_variance as _sv
    from .plots.annotations import addCMSBits
    from .plots.utils import saveFig
    from .plots.common import PlotConfiguration

    pc = plot_configuration or PlotConfiguration()
    sr, crs = tuple(sr), [tuple(c_) for c_ in crs]
    bkg = [x for x in group if re.search(background_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not bkg:
        print(f"[GPNoiseTest] skipping {output_path}: no background dataset matches {background_regex!r} [{common_meta.get('pipeline', '')}]")
        return None
    hb = sum_histograms(bkg)
    meta = [x.metadata for x in group]
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    cats = {"": (None, None)} if not hww_categories else {k: tuple((list(v) + [None, None])[:2]) for k, v in hww_categories.items()}
    all_rows = []
    for cname, rng in cats.items():
        try:
            values, variances, edges, cut_txt = _project(hb, score_cut, mass_axis, hww_axis if hww_categories else None, rng if hww_categories else None)
        except Exception as e:
            print(f"[GPNoiseTest] category {cname!r} skipped: {e!r}")
            continue
        centers, sr_m, cr_m = bin_masks(edges, sr, crs)
        x_cr, y_cr, v_cr = centers[cr_m], values[cr_m], variances[cr_m]
        v_ref = _sv(x_cr, y_cr, v_cr) if smooth_var else v_cr                    # the noise the analysis actually uses
        v_ref = np.where(v_ref > 0, v_ref, v_ref[v_ref > 0].min() if (v_ref > 0).any() else 1.0)
        settings = [("MC statistical uncertainties (as in the analysis)", variances, smooth_var, "k", "-")]
        for k_, nr in enumerate(noise_rel):
            settings.append((f"noise set to {nr:g} x (largest control bin), same in every bin", np.full_like(variances, (nr * float(np.max(y_cr))) ** 2), False,
                             ["tab:red", "tab:orange", "tab:purple", "tab:brown"][k_ % 4], "--"))
        for k_, s in enumerate(variance_scales):
            settings.append((f"MC statistical uncertainties x{s:g} in variance", variances * s, smooth_var, ["tab:blue", "tab:cyan", "tab:green"][k_ % 3], ":"))
        res = []
        for lab, var_i, sm_flag, col, ls in settings:
            try:
                r = predict_window(edges, values, var_i, sr, crs, jackknife=False, smooth_var=sm_flag, mean=mean_model)
            except Exception as e:
                print(f"[GPNoiseTest] {cname!r} {lab}: fit failed ({e!r})")
                continue
            f_cr = np.interp(x_cr, r["curve_x"], r["curve_mean"])
            chi2 = float(np.sum((y_cr - f_cr) ** 2 / v_ref))
            res.append((lab, col, ls, r, chi2))
            all_rows.append({"category": cname or "inclusive", "setting": lab, "pred_SR": r["pred"], "pred_err": r["pred_err"], "sigma": r["sigma"], "ell": r["ell"],
                             "chi2_vs_MC_stat": chi2, "n_control_bins": len(x_cr), "mc_SR": r["obs"]})
        if len(res) < 2:
            continue
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(9.5, 8.0), sharex=True, gridspec_kw={"height_ratios": [3.2, 1.2], "hspace": 0.05})
        norm = float(np.nansum(values[cr_m]))
        ctr = centers
        ok = np.isfinite(values)
        ax.errorbar(ctr[cr_m], values[cr_m], yerr=np.sqrt(np.clip(variances[cr_m], 0, None)), fmt="o", color="k", ms=3.8, lw=1.0, label="background MC, control bins (fitted)")
        ax.errorbar(ctr[~cr_m], values[~cr_m], yerr=np.sqrt(np.clip(variances[~cr_m], 0, None)), fmt="o", color="0.6", mfc="none", ms=3.0, lw=0.7, label="other bins (not fitted)")
        ref = res[0][3]
        for lab, col, ls, r, chi2 in res:
            cx, cm_, csd = np.asarray(r["curve_x"]), np.asarray(r["curve_mean"]), np.asarray(r["curve_sd"])
            ax.plot(cx, cm_, color=col, ls=ls, lw=2.0,
                    label=f"{lab}\n   SR fit {r['pred']:.4g} $\\pm$ {r['pred_err']:.2g}, $\\sigma$={r['sigma']:.2g}, $\\ell$={r['ell']:.3g} GeV, $\\chi^2$/N = {chi2:.1f}/{len(x_cr)}")
            ax.fill_between(cx, cm_ - csd, cm_ + csd, color=col, alpha=0.12, lw=0)
            axr.plot(cx, np.interp(cx, ref["curve_x"], ref["curve_mean"]) * 0 + cm_ / np.where(np.interp(cx, ref["curve_x"], ref["curve_mean"]) > 0, np.interp(cx, ref["curve_x"], ref["curve_mean"]), np.nan),
                     color=col, ls=ls, lw=1.8)
        for lo_, hi_ in crs:
            ax.axvline(lo_, color="tab:blue", lw=0.6, ls="--"); ax.axvline(hi_, color="tab:blue", lw=0.6, ls="--")
        ax.axvspan(sr[0], sr[1], color="tab:red", alpha=0.07)
        axr.axvspan(sr[0], sr[1], color="tab:red", alpha=0.07)
        axr.axhline(1.0, color="k", lw=0.8)
        axr.set_ylim(0.8, 1.2)
        axr.set_ylabel("fit / default fit", fontsize=12)
        axr.set_xlabel(mass_label, fontsize=13)
        ax.set_ylabel("background MC [events / bin]", fontsize=12)
        lo_x = min(c_[0] for c_ in crs) - 20
        hi_x = max(c_[1] for c_ in crs) + 20
        ax.set_xlim(*(plot_range if plot_range else (lo_x, hi_x)))
        ymax = float(np.nanmax(values[(ctr > ax.get_xlim()[0]) & (ctr < ax.get_xlim()[1]) & ok])) if ok.any() else 1.0
        ax.set_ylim(0, 1.45 * ymax)
        ax.legend(fontsize=8.4, frameon=False, loc="upper right")
        addCMSBits(ax, meta, extra_text=f"{common_meta.get('pipeline', '')}", plot_configuration=pc)
        path = out_path(stem, "png", f"{('_' + cname) if cname else ''}{ext}", "noise_test")
        saveFig(fig, path, extension=pc.image_type)
        plt.close(fig)
        print(f"\n[GPNoiseTest] {cname or 'inclusive'}{cut_txt}: SR window {sr[0]:g}-{sr[1]:g}, control {crs}")
        print(f"    {'noise setting':70s} {'SR fit':>11s} {'+/-':>9s} {'sigma':>8s} {'ell':>7s} {'chi2/N vs MC stat.':>19s}")
        for lab, col, ls, r, chi2 in res:
            print(f"    {lab:70s} {r['pred']:11.5g} {r['pred_err']:9.3g} {r['sigma']:8.3g} {r['ell']:7.3g} {chi2:10.1f}/{len(x_cr)}")
        print(f"    -> {path}")
    if all_rows:
        pth = out_path(stem, "csv", "_noise_test.csv")
        with open(pth, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(all_rows[0])); wr.writeheader(); wr.writerows(all_rows)
        print(f"[GPNoiseTest] table -> {pth}")
    return all_rows


@define
class GPNoiseTest(BasePostprocessor):
    """
    Proof that the fit uses the statistical uncertainty: the SAME data, the SAME GP code, only the per-bin noise changes. One overlay per category:
    the fit with the real MC statistical uncertainties (what the analysis uses), with a tiny constant noise (noise_rel x the largest control bin; the
    GP then follows the bins), and with the MC variances scaled up (variance_scales). Prints and writes (csv) the SR fit, its error, sigma, ell and
    chi2 of every setting, with chi2 always measured against the real MC uncertainties.
    Input: 2D (m_bb, score) histogram, or the 3D (m_bb, m_3j, score) one with hww_axis and hww_categories (as GPBackgroundEstimate; for the Run C
    4D histogram add a MergeAxes on the Won axis in the structure). MC only. Writes <folder>/png/noise_test/<name>_<category>.png and <folder>/csv/.
    """
    output_name: str
    background_regex: str
    score_cut: float
    mass_axis: int = 0
    hww_axis: int | None = None
    hww_categories: dict | None = None
    sr: List[float] = field(factory=lambda: [100.0, 150.0])
    crs: List[List[float]] = field(factory=lambda: [[50.0, 100.0], [150.0, 200.0]])
    noise_rel: list = field(factory=lambda: [0.01, 0.05])
    variance_scales: list = field(factory=lambda: [])
    plot_range: List[float] | None = None
    mass_label: str = "m(bb) [GeV]"
    smooth_variance: bool = True
    mean_model: str = "exp"

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(makeGPNoiseTest, group, common_meta, output_path, self.background_regex, self.score_cut, mass_axis=self.mass_axis,
                         hww_axis=self.hww_axis, hww_categories=self.hww_categories, sr=self.sr, crs=self.crs, noise_rel=self.noise_rel,
                         variance_scales=self.variance_scales, plot_range=self.plot_range, mass_label=self.mass_label, smooth_var=self.smooth_variance,
                         mean_model=self.mean_model, plot_configuration=pc)


# ----------------------------------------------------------------------------------------------------------------------------------
# Signal m_bb window: where is the signal peak, how wide is it, and how much of the signal does a given window hold? MC only.
# ----------------------------------------------------------------------------------------------------------------------------------
def _gauss_core_fit(c, v, w, n_iter=5, half_width=1.5):
    """Gaussian fit to the core of a (weighted) peak: start at the highest smoothed bin, then refit in mu +- half_width*sigma until it settles.
    Returns (mu, sigma, mu_err, sigma_err, n_bins_used); the RMS/tails (neutrinos, FSR) do not enter, only the core."""
    from scipy.optimize import curve_fit
    c, v, w = np.asarray(c, float), np.asarray(v, float), np.asarray(w, float)
    sm = np.convolve(v, np.ones(3) / 3.0, mode="same")
    p = int(np.argmax(sm))
    mu = float(c[p])
    above = np.where(sm >= 0.5 * sm[p])[0]
    sig = max(float(c[above.max()] - c[above.min()]) / 2.355, 2.0 * float(np.median(np.diff(c))))
    best = None
    for _ in range(n_iter):
        m = np.abs(c - mu) <= half_width * sig
        if m.sum() < 4:
            break
        err = np.sqrt(np.clip(w[m], 0, None))
        err = np.where(err > 0, err, np.max(err[err > 0]) if (err > 0).any() else 1.0)
        try:
            popt, pcov = curve_fit(lambda x, a, m_, s_: a * np.exp(-0.5 * ((x - m_) / s_) ** 2), c[m], v[m], p0=[float(v[m].max()), mu, sig], sigma=err, absolute_sigma=True,
                                   maxfev=4000)
        except Exception:
            break
        mu_new, sig_new = float(popt[1]), abs(float(popt[2]))
        best = (mu_new, sig_new, float(np.sqrt(pcov[1, 1])), float(np.sqrt(pcov[2, 2])), int(m.sum()))
        if abs(mu_new - mu) < 0.05 and abs(sig_new - sig) < 0.05:
            mu, sig = mu_new, sig_new
            break
        mu, sig = mu_new, sig_new
    return best


def _cdf_fn(edges, v):
    cum = np.concatenate([[0.0], np.cumsum(np.clip(v, 0, None))])
    cum = cum / cum[-1]
    return lambda x: np.interp(x, edges, cum)


def _shortest_interval(edges, v, frac, step=0.25):
    F = _cdf_fn(edges, v)
    grid = np.arange(edges[0], edges[-1] + 1e-9, step)
    best = (np.inf, None, None)
    for lo in grid:
        f0 = F(lo)
        need = f0 + frac
        if need > 1.0 + 1e-12:
            break
        hi = float(np.interp(need, F(grid), grid))
        if hi - lo < best[0]:
            best = (hi - lo, float(lo), hi)
    return best[1], best[2]


def makeSignalMassWindow(group, common_meta, output_path, signal_regex, cuts, plot_cut, mass_axis=0, score_axis=None, sr=(100.0, 150.0),
                         crs=((50.0, 100.0), (150.0, 200.0)), k_sigma=(1.0, 1.5, 2.0), shortest=(0.68, 0.87, 0.95), plot_range=None, mass_label="m(bb) [GeV]",
                         plot_configuration=None):
    from .plots.annotations import addCMSBits
    from .plots.utils import saveFig
    from .plots.common import PlotConfiguration

    pc = plot_configuration or PlotConfiguration()
    sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not sig:
        print(f"[SignalMassWindow] skipping {output_path}: no signal dataset matches {signal_regex!r} [{common_meta.get('pipeline', '')}]")
        return None
    hs = sum_histograms(sig)
    meta = [x.metadata for x in group]
    if score_axis is None:
        score_axis = hs.ndim - 1
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    shapes = {}
    for cut in cuts:
        v, w, edges = _cut_projection(hs, mass_axis, score_axis, cut)
        if v.sum() <= 0:
            print(f"[SignalMassWindow] score >= {cut:g}: no signal, skipped")
            continue
        c = 0.5 * (edges[1:] + edges[:-1])
        F = _cdf_fn(edges, v)
        fit = _gauss_core_fit(c, v, w)
        mean = float(np.sum(c * v) / np.sum(v))
        rms = float(np.sqrt(np.sum(((c - mean) ** 2) * v) / np.sum(v)))
        med = float(np.interp(0.5, F(edges), edges))
        row = {"score_cut": cut, "n_eff": float(v.sum() ** 2 / max(w.sum(), 1e-30)), "signal_yield": float(v.sum()), "median": med, "mean": mean, "rms": rms}
        if fit is None:
            print(f"[SignalMassWindow] score >= {cut:g}: Gaussian core fit failed (too few bins)")
            row.update({"mu": np.nan, "sigma": np.nan})
        else:
            mu, sg, emu, esg, nb = fit
            row.update({"mu": mu, "mu_err": emu, "sigma": sg, "sigma_err": esg, "fit_bins": nb})
            for k in k_sigma:
                row[f"frac_mu_pm_{k:g}sigma"] = float(F(mu + k * sg) - F(mu - k * sg))
        row["frac_in_SR"] = float(F(sr[1]) - F(sr[0]))
        row["frac_in_CRs"] = float(sum(F(b) - F(a) for a, b in crs))
        row["frac_below_50"] = float(F(50.0)); row["frac_above_200"] = float(1.0 - F(200.0))
        for f in shortest:
            lo, hi = _shortest_interval(edges, v, f)
            row[f"shortest_{int(round(f * 100))}_lo"], row[f"shortest_{int(round(f * 100))}_hi"] = lo, hi
        rows.append(row)
        shapes[cut] = (c, v, w, edges, row)
    if not rows:
        return None
    # ---- table
    print(f"\n[SignalMassWindow] signal m_bb [{common_meta.get('pipeline', '')}], current SR {sr[0]:g}-{sr[1]:g}; the m_bb bin width is {np.diff(shapes[rows[0]['score_cut']][3])[0]:g} GeV (limits how well mu is known)")
    print(f"  {'score>=':>8s} {'N_eff':>7s} {'median':>7s} {'mean':>6s} {'rms':>6s} | {'mu(core)':>13s} {'sigma(core)':>14s} | " + " ".join(f"{'in mu+-'+format(k, 'g')+'s':>10s}" for k in k_sigma) + f" | {'in SR':>6s} {'in CRs':>7s}")
    for r in rows:
        mu_t = f"{r['mu']:6.1f}+-{r.get('mu_err', np.nan):4.1f}" if np.isfinite(r["mu"]) else "   n/a"
        sg_t = f"{r['sigma']:6.1f}+-{r.get('sigma_err', np.nan):4.1f}" if np.isfinite(r["sigma"]) else "   n/a"
        fr = " ".join(f"{r.get(f'frac_mu_pm_{k:g}sigma', np.nan):10.3f}" for k in k_sigma)
        print(f"  {r['score_cut']:8.2f} {r['n_eff']:7.0f} {r['median']:7.1f} {r['mean']:6.1f} {r['rms']:6.1f} | {mu_t:>13s} {sg_t:>14s} | {fr} | {r['frac_in_SR']:6.3f} {r['frac_in_CRs']:7.4f}")
    print("  shortest intervals holding a fraction f of the signal (no Gaussian assumption):")
    for r in rows:
        print(f"    score >= {r['score_cut']:g}: " + ",  ".join(f"{int(round(f * 100))}%: [{r[f'shortest_{int(round(f * 100))}_lo']:.1f}, {r[f'shortest_{int(round(f * 100))}_hi']:.1f}] (width {r[f'shortest_{int(round(f * 100))}_hi'] - r[f'shortest_{int(round(f * 100))}_lo']:.1f})" for f in shortest))
    ref = shapes.get(plot_cut) or shapes[rows[-1]["score_cut"]]
    cr_, vr_, wr_, er_, rr_ = ref
    if np.isfinite(rr_["mu"]):
        lo1, hi1 = rr_["mu"] - rr_["sigma"], rr_["mu"] + rr_["sigma"]
        snap = lambda x: float(er_[int(np.argmin(np.abs(er_ - x)))])
        slo, shi = snap(lo1), snap(hi1)
        F_ = _cdf_fn(er_, vr_)
        print(f"  -> reference cut score >= {rr_['score_cut']:g}: mu = {rr_['mu']:.1f}, sigma = {rr_['sigma']:.1f} GeV; mu +- 1 sigma = [{lo1:.1f}, {hi1:.1f}], snapped to bin edges [{slo:g}, {shi:g}] "
              f"({int(round((shi - slo) / np.diff(er_)[0]))} bins, holds {F_(shi) - F_(slo):.3f} of the signal)")
        print(f"     yaml:  sr: [{slo:g}, {shi:g}]")
    # ---- plot: normalised signal shapes, the fit of the reference cut, the windows
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    cols = ["0.45", "tab:green", "tab:orange", "tab:red", "tab:purple", "tab:brown"]
    for i, (cut, (c, v, w, edges, r)) in enumerate(shapes.items()):
        area = np.sum(v) * np.diff(edges)[0]
        ax.step(edges, np.concatenate([v, v[-1:]]) / area, where="post", color=cols[i % len(cols)], lw=2.2 if cut == rr_["score_cut"] else 1.3, alpha=1.0 if cut == rr_["score_cut"] else 0.75,
                label=("no score cut" if cut <= 0 else f"score $\\geq$ {cut:g}") + (f"  ($\\mu$={r['mu']:.1f}, $\\sigma$={r['sigma']:.1f})" if np.isfinite(r["mu"]) else ""))
    if np.isfinite(rr_["mu"]):
        xx = np.linspace(er_[0], er_[-1], 600)
        a_ = np.max(vr_) / (np.sum(vr_) * np.diff(er_)[0])
        pk = float(np.max(vr_[np.abs(cr_ - rr_["mu"]) <= 1.5 * rr_["sigma"]])) if (np.abs(cr_ - rr_["mu"]) <= 1.5 * rr_["sigma"]).any() else float(vr_.max())
        ax.plot(xx, pk / (np.sum(vr_) * np.diff(er_)[0]) * np.exp(-0.5 * ((xx - rr_["mu"]) / rr_["sigma"]) ** 2), "k--", lw=1.4, label="Gaussian core, reference cut")
        ax.axvspan(rr_["mu"] - rr_["sigma"], rr_["mu"] + rr_["sigma"], color="tab:blue", alpha=0.16, label=f"$\\mu\\pm1\\sigma$ = [{rr_['mu'] - rr_['sigma']:.0f}, {rr_['mu'] + rr_['sigma']:.0f}]")
    ax.axvline(sr[0], color="tab:red", lw=1.0, ls=":"); ax.axvline(sr[1], color="tab:red", lw=1.0, ls=":", label=f"current SR {sr[0]:g}-{sr[1]:g}")
    ax.set_xlabel(mass_label, fontsize=13); ax.set_ylabel("signal, normalised to unit area [1/GeV]", fontsize=12)
    ax.set_xlim(*(plot_range if plot_range else (0, 250)))
    ax.set_ylim(0, 1.5 * ax.get_ylim()[1] / 1.05)
    ax.legend(fontsize=9.5, frameon=False, loc="upper right")
    addCMSBits(ax, meta, extra_text=f"{common_meta.get('pipeline', '')}", plot_configuration=pc)
    path = out_path(stem, "png", ext, "sig_window")
    saveFig(fig, path, extension=pc.image_type)
    plt.close(fig)
    pth = out_path(stem, "csv", "_signal_window.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "score_cut", k))
    with open(pth, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print(f"[SignalMassWindow] -> {path}\n[SignalMassWindow] table -> {pth}")
    return rows


@define
class SignalMassWindow(BasePostprocessor):
    """
    Where is the signal peak in m_bb and how wide is it? For each score cut: the Gaussian-core mean and sigma (the tails from neutrinos / FSR are not
    in sigma), median, mean and RMS, the signal fraction inside mu +- k sigma, inside the current SR and in the control bands, and the shortest
    intervals holding 68 / 87 / 95% of the signal. Prints a table and the suggested sr (mu +- 1 sigma snapped to bin edges) for the reference cut.
    MC only (signal). Input: any histogram with an m_bb axis and a score axis (2D, the 3D Run A one, or the 4D Run C one; the other axes are summed
    including their overflow). Writes <folder>/png/sig_window/<name>.png and <folder>/csv/<name>_signal_window.csv.
    """
    output_name: str
    signal_regex: str
    cuts: list = field(factory=lambda: [0.0, 0.5, 0.7, 0.9, 0.95])
    plot_cut: float = 0.9
    mass_axis: int = 0
    score_axis: int | None = None
    sr: List[float] = field(factory=lambda: [100.0, 150.0])
    crs: List[List[float]] = field(factory=lambda: [[50.0, 100.0], [150.0, 200.0]])
    k_sigma: list = field(factory=lambda: [1.0, 1.5, 2.0])
    shortest: list = field(factory=lambda: [0.68, 0.87, 0.95])
    plot_range: List[float] | None = None
    mass_label: str = "m(bb) [GeV]"

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(makeSignalMassWindow, group, common_meta, output_path, self.signal_regex, list(self.cuts), self.plot_cut, mass_axis=self.mass_axis,
                         score_axis=self.score_axis, sr=self.sr, crs=self.crs, k_sigma=list(self.k_sigma), shortest=list(self.shortest), plot_range=self.plot_range,
                         mass_label=self.mass_label, plot_configuration=pc)


# ----------------------------------------------------------------------------------------------------------------------------------
# Window metric study: why "pick the window that maximises the sensitivity" is not a well-posed question for a shape fit. MC only.
# ----------------------------------------------------------------------------------------------------------------------------------
def makeWindowMetricStudy(group, common_meta, output_path, background_regex, signal_regex, score_cut, mass_axis=0, hww_axis=None, hww_categories=None,
                          center=None, half_widths=None, f_list=(0.0, 0.002, 0.005), mass_range=(50.0, 250.0), compare_windows=((100.0, 150.0), (105.0, 140.0), (105.0, 170.0), (105.0, 135.0)),
                          ref_window=(100.0, 150.0), plot_configuration=None):
    from .plots.annotations import addCMSBits
    from .plots.utils import saveFig
    from .plots.common import PlotConfiguration

    pc = plot_configuration or PlotConfiguration()
    bkg = [x for x in group if re.search(background_regex, str(x[1].get("dataset_name", ""))) is not None]
    sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
    if not bkg or not sig:
        print(f"[WindowMetricStudy] skipping {output_path}: background {len(bkg)} / signal {len(sig)} datasets matched")
        return None
    hb, hs = sum_histograms(bkg), sum_histograms(sig)
    meta = [x.metadata for x in group]
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    cats = {"": (None, None)} if not hww_categories else {k: tuple((list(v) + [None, None])[:2]) for k, v in hww_categories.items()}
    B, S = [], []
    edges = None
    for cname, rng in cats.items():
        vb, _wb, eb, _ = _project(hb, score_cut, mass_axis, hww_axis if hww_categories else None, rng if hww_categories else None)
        vs, _ws, es, _ = _project(hs, score_cut, mass_axis, hww_axis if hww_categories else None, rng if hww_categories else None)
        B.append(np.clip(vb, 0, None)); S.append(vs); edges = eb
    B, S = np.array(B), np.array(S)                      # (category, m_bb bin)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    if center is None:
        fit = _gauss_core_fit(ctr, S.sum(axis=0), np.abs(S).sum(axis=0))
        center = fit[0] if fit else 120.0
    snap = lambda x: float(edges[int(np.argmin(np.abs(edges - x)))])
    sel = lambda a, b: (edges[:-1] >= a - 1e-6) & (edges[1:] <= b + 1e-6)

    def metrics(a, b):
        m = sel(a, b)
        if m.sum() == 0:
            return None
        s, bk = S[:, m], B[:, m]
        z_int = float(np.sum(s.sum(axis=1) ** 2 / np.maximum(bk.sum(axis=1), 1e-30)))
        z_bin = [float(np.sum(s ** 2 / np.maximum(bk * (1 + (f ** 2) * bk), 1e-30))) for f in f_list]
        return z_int, z_bin

    lo_m, hi_m = mass_range
    hws = list(half_widths) if half_widths else list(np.arange(5.0, min(center - lo_m, hi_m - center) + 1e-9, 5.0))
    ref = metrics(*[snap(x) for x in ref_window])
    rows = []
    for h in hws:
        a, b = snap(center - h), snap(center + h)
        mt = metrics(a, b)
        if mt is None:
            continue
        rows.append({"half_width": h, "lo": a, "hi": b, "n_bins": int(sel(a, b).sum()), "Z_int/Z_ref": float(np.sqrt(mt[0] / ref[0])),
                     **{f"Z_bin(f={f:g})/Z_ref": float(np.sqrt(mt[1][i] / ref[1][i])) for i, f in enumerate(f_list)}})
    print(f"\n[WindowMetricStudy] {common_meta.get('pipeline', '')}: score >= {score_cut:g}, {len(cats)} categor{'ies' if len(cats) != 1 else 'y'}, windows centred on {center:.1f} GeV, "
          f"each metric relative to the same metric in {ref_window[0]:g}-{ref_window[1]:g}")
    print("   Z_int = sqrt(sum_cat (sum_bins s)^2 / sum_bins b)  (one counting bin per category; what the window scan used)")
    print("   Z_bin = sqrt(sum_cat sum_bins s_i^2 / (b_i + f^2 b_i^2))  (every m_bb bin is its own measurement, bin-level relative background uncertainty f)")
    print(f"   {'window':>12s} {'bins':>4s} {'Z_int':>7s} " + " ".join(f"{'Z_bin f=' + format(f, 'g'):>13s}" for f in f_list))
    for r in rows:
        print(f"   {r['lo']:5.0f}-{r['hi']:<6.0f} {r['n_bins']:4d} {r['Z_int/Z_ref']:7.3f} " + " ".join(f"{r[f'Z_bin(f={f:g})/Z_ref']:13.3f}" for f in f_list))
    # ---- ranking of the windows that were also run through Combine
    print("   the windows compared with Combine (ratio of Z to the reference window; expected limit ~ 1/Z):")
    cw = []
    for a0, b0 in compare_windows:
        a, b = snap(a0), snap(b0)
        mt = metrics(a, b)
        if mt is None:
            continue
        cw.append({"window": f"{a:g}-{b:g}", "Z_int/Z_ref": float(np.sqrt(mt[0] / ref[0])), **{f"Z_bin(f={f:g})/Z_ref": float(np.sqrt(mt[1][i] / ref[1][i])) for i, f in enumerate(f_list)}})
        print(f"   {a:5.0f}-{b:<6.0f}  Z_int {cw[-1]['Z_int/Z_ref']:6.3f}   " + "  ".join(f"Z_bin(f={f:g}) {cw[-1][f'Z_bin(f={f:g})/Z_ref']:6.3f}" for f in f_list))
    # ---- optimum of each metric over every window inside mass_range
    ia = [i for i in range(len(edges) - 1) if edges[i] >= lo_m - 1e-6 and edges[i] < center]
    ib = [i for i in range(len(edges) - 1) if edges[i + 1] <= hi_m + 1e-6 and edges[i + 1] > center]
    best = {"int": (-1, None)}
    for i, f in enumerate(f_list):
        best[f"bin{i}"] = (-1, None)
    for i0 in ia:
        for i1 in ib:
            mt = metrics(edges[i0], edges[i1 + 1])
            if mt is None:
                continue
            if mt[0] > best["int"][0]:
                best["int"] = (mt[0], (edges[i0], edges[i1 + 1]))
            for k, zb in enumerate(mt[1]):
                if zb > best[f"bin{k}"][0]:
                    best[f"bin{k}"] = (zb, (edges[i0], edges[i1 + 1]))
    print(f"   best window over every [lo, hi] inside {lo_m:g}-{hi_m:g} GeV:")
    print(f"     Z_int          : {best['int'][1][0]:g}-{best['int'][1][1]:g}  (Z/Z_ref {np.sqrt(best['int'][0] / ref[0]):.3f})")
    for k, f in enumerate(f_list):
        w_ = best[f"bin{k}"][1]
        print(f"     Z_bin, f={f:<6g}: {w_[0]:g}-{w_[1]:g}  (Z/Z_ref {np.sqrt(best[f'bin{k}'][0] / ref[1][k]):.3f})")
    # ---- plot
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    x = [r["half_width"] for r in rows]
    ax.plot(x, [r["Z_int/Z_ref"] for r in rows], "o-", color="tab:red", lw=2.2, label="window-integrated $Z_{int}$ (one counting bin; what the scan used)")
    for i, f in enumerate(f_list):
        ax.plot(x, [r[f"Z_bin(f={f:g})/Z_ref"] for r in rows], "s--", color=["tab:blue", "tab:green", "tab:purple", "tab:orange"][i % 4], lw=1.6, ms=4.5,
                label=f"bin-by-bin $Z_{{bin}}$, background uncertainty f = {f:g}")
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.set_xlabel(f"half-width of the window around {center:.0f} GeV [GeV]", fontsize=13)
    ax.set_ylabel("Z / Z(100-150 GeV)", fontsize=13)
    ax.legend(fontsize=9.5, frameon=False, loc="lower right")
    addCMSBits(ax, meta, extra_text=f"{common_meta.get('pipeline', '')}", plot_configuration=pc)
    path = out_path(stem, "png", ext, "window_metric")
    saveFig(fig, path, extension=pc.image_type)
    plt.close(fig)
    pth = out_path(stem, "csv", "_window_metric.csv")
    with open(pth, "w", newline="") as f_:
        wr = csv.DictWriter(f_, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"[WindowMetricStudy] -> {path}\n[WindowMetricStudy] table -> {pth}")
    return rows


@define
class WindowMetricStudy(BasePostprocessor):
    """
    Why choosing the window that maximises a sensitivity metric is not well posed for a shape fit. For symmetric windows around the signal peak it
    compares (a) Z_int, the window-integrated metric of the old scan (one counting bin per category), with (b) Z_bin, the bin-by-bin metric that a
    binned fit actually uses, for several assumed bin-level background uncertainties f. Z_bin without uncertainty can only grow with the window (every
    bin adds a non-negative term), Z_int is subadditive (Cauchy-Schwarz) and has a maximum only because it lumps bins; with f > 0 an optimum appears
    that is set by f, not by the signal. Also prints how both metrics rank the windows that were run through Combine. MC only.
    Input as GPBackgroundEstimate (3D with hww_axis + hww_categories; for the Run C 4D histogram add a MergeAxes on the Won axis in the structure).
    """
    output_name: str
    background_regex: str
    signal_regex: str
    score_cut: float
    mass_axis: int = 0
    hww_axis: int | None = None
    hww_categories: dict | None = None
    center: float | None = None
    half_widths: list | None = None
    f_list: list = field(factory=lambda: [0.0, 0.002, 0.005])
    mass_range: List[float] = field(factory=lambda: [50.0, 250.0])
    compare_windows: list = field(factory=lambda: [[100.0, 150.0], [105.0, 140.0], [105.0, 170.0], [105.0, 135.0]])
    ref_window: List[float] = field(factory=lambda: [100.0, 150.0])

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(makeWindowMetricStudy, group, common_meta, output_path, self.background_regex, self.signal_regex, self.score_cut, mass_axis=self.mass_axis,
                         hww_axis=self.hww_axis, hww_categories=self.hww_categories, center=self.center, half_widths=self.half_widths, f_list=list(self.f_list),
                         mass_range=tuple(self.mass_range), compare_windows=[tuple(w) for w in self.compare_windows], ref_window=tuple(self.ref_window), plot_configuration=pc)


# ----------------------------------------------------------------------------------------------------------------------------------
# Tight score cuts: signal / background efficiency and the effective number of background MC events, from a finely binned 1D score histogram.
# ----------------------------------------------------------------------------------------------------------------------------------
def makeScoreTailScan(group, common_meta, output_path, signal_regex, components, cuts, target_sig_eff, label, plot_configuration=None):
    from .plots.annotations import addCMSBits
    from .plots.utils import saveFig
    from .plots.common import PlotConfiguration

    pc = plot_configuration or PlotConfiguration()
    sig = [x for x in group if re.search(signal_regex, str(x[1].get("dataset_name", ""))) is not None]
    comp = {n: [x for x in group if re.search(rx, str(x[1].get("dataset_name", ""))) is not None] for n, rx in components.items()}
    comp = {n: g for n, g in comp.items() if g}
    if not sig or not comp:
        print(f"[ScoreTailScan] skipping {output_path}: signal {len(sig)} datasets, background components {list(comp)} [{common_meta.get('pipeline', '')}]")
        return None
    meta = [x.metadata for x in group]

    def arrays(items):
        h = sum_histograms(items)
        if h.ndim != 1:
            raise RuntimeError(f"ScoreTailScan needs a 1D score histogram, got {h.ndim}D")
        v = np.asarray(h.values(flow=True), float)
        w = h.variances(flow=True)
        w = v.copy() if w is None else np.asarray(w, float)
        ax = h.axes[0]
        uf = 1 if ax.traits.underflow else 0
        return v, w, np.asarray(ax.edges, float), uf

    def tail(v, w, edges, uf, c):
        """sum of the bins whose lower edge is >= c (the overflow bin included)."""
        lo = edges[:-1]
        sel = np.zeros(v.shape[0], bool)
        sel[uf: uf + len(lo)] = lo >= c - 1e-9
        if v.shape[0] > uf + len(lo):
            sel[-1] = True
        return float(v[sel].sum()), float(w[sel].sum())

    vs, ws, es, ufs = arrays(sig)
    tot_s = float(vs.sum())
    carr = {n: arrays(g) for n, g in comp.items()}
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    allc = sorted({round(float(c), 6) for c in cuts} | {float(e) for e in es[1:-1][::max(1, len(es) // 400)]})
    rows = []
    for c in allc:
        s, _ = tail(vs, ws, es, ufs, c)
        row = {"cut": c, "sig_eff": s / tot_s, "S": s}
        btot = bw2 = 0.0
        for n, (v, w, e, uf) in carr.items():
            b, bw = tail(v, w, e, uf, c)
            row[f"{n}_eff"] = b / float(v.sum()) if v.sum() > 0 else float("nan")
            row[f"{n}_yield"] = b
            btot += b; bw2 += bw
        row["B"] = btot
        row["bkg_eff"] = btot / sum(float(v.sum()) for v, _, _, _ in carr.values())
        row["N_eff_bkg"] = float(btot ** 2 / bw2) if bw2 > 0 else 0.0
        row["S/sqrtB"] = float(s / np.sqrt(btot)) if btot > 0 else float("nan")
        rows.append(row)
    print(f"\n[ScoreTailScan] {label} [{common_meta.get('pipeline', '')}]: signal {tot_s:.5g} events in the histogram; background components {list(comp)}")
    print(f"   {'cut':>7s} {'sig eff':>8s} {'bkg eff':>9s} " + " ".join(f"{n + ' eff':>10s}" for n in comp) + f" {'N_eff(bkg)':>11s} {'S/sqrt(B)':>10s}")
    shown = sorted({round(float(c), 6) for c in cuts})
    for r in rows:
        if r["cut"] in shown:
            print(f"   {r['cut']:7.4f} {r['sig_eff']:8.4f} {r['bkg_eff']:9.3e} " + " ".join(f"{r[n + '_eff']:10.3e}" for n in comp) + f" {r['N_eff_bkg']:11.1f} {r['S/sqrtB']:10.4f}")
    for t in target_sig_eff:
        best = min(rows, key=lambda r: abs(r["sig_eff"] - t))
        print(f"   signal efficiency {t:.3f}: cut {best['cut']:.4f} gives {best['sig_eff']:.4f}, background efficiency {best['bkg_eff']:.3e}, N_eff(bkg) = {best['N_eff_bkg']:.1f}, S/sqrt(B) = {best['S/sqrtB']:.3f}")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"wspace": 0.28})
    se = np.array([r["sig_eff"] for r in rows]); be = np.array([r["bkg_eff"] for r in rows]); ne = np.array([r["N_eff_bkg"] for r in rows])
    ok = (be > 0)
    ax1.plot(se[ok], be[ok], "k-", lw=1.8)
    for c in shown:
        r = next(r for r in rows if r["cut"] == c)
        if r["bkg_eff"] > 0:
            ax1.plot([r["sig_eff"]], [r["bkg_eff"]], "o", color="tab:red", ms=4.5)
            ax1.annotate(f"{c:g}", (r["sig_eff"], r["bkg_eff"]), textcoords="offset points", xytext=(5, 4), fontsize=8,
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax1.set_yscale("log"); ax1.set_xlabel("signal efficiency", fontsize=12); ax1.set_ylabel("background efficiency", fontsize=12)
    ax2.plot(se[ok], ne[ok], "k-", lw=1.8)
    ax2.set_yscale("log"); ax2.set_xlabel("signal efficiency", fontsize=12); ax2.set_ylabel("effective number of background MC events", fontsize=12)
    ax2.axhline(100, color="tab:red", lw=0.8, ls=":")
    for a_ in (ax1, ax2):
        a_.set_xlim(0, 1.0)
    addCMSBits(ax1, meta, extra_text=label, plot_configuration=pc)
    path = out_path(stem, "png", ext, "score_tail")
    saveFig(fig, path, extension=pc.image_type)
    plt.close(fig)
    pth = out_path(stem, "csv", "_score_tail.csv")
    with open(pth, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"[ScoreTailScan] -> {path}\n[ScoreTailScan] table -> {pth}")
    return rows


@define
class ScoreTailScan(BasePostprocessor):
    """
    Signal and background efficiency at tight score cuts, and how many background MC events are left (N_eff = (sum w)^2 / sum w^2). Input: a finely binned
    1D histogram of the signal-class score (e.g. Disc2_sig_fine, 1000 bins) per dataset. The signal efficiency is relative to all events in the histogram
    (flow included); the target_sig_eff list reports the cut that gives each signal efficiency. A tiny N_eff at a tight cut means the limit there is
    driven by a handful of weighted MC events. MC only. Writes <folder>/png/score_tail/<name>.png and <folder>/csv/<name>_score_tail.csv.
    """
    output_name: str
    signal_regex: str
    label: str = "classifier"
    components: dict = field(factory=lambda: {"QCD": "(?i)^qcd", "ttbar": "(?i)^tt_"})
    cuts: list = field(factory=lambda: [0.5, 0.7, 0.9, 0.95, 0.97, 0.98, 0.985, 0.989, 0.99, 0.995, 0.999])
    target_sig_eff: list = field(factory=lambda: [0.11, 0.18, 0.30, 0.44])

    def getRunFuncs(self, group, prefix=None):
        common_meta = commonDict(group)
        output_path = dotFormat(self.output_name, **dict(dictToDot(common_meta)), prefix=prefix)
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(makeScoreTailScan, group, common_meta, output_path, self.signal_regex, dict(self.components), list(self.cuts), list(self.target_sig_eff),
                         self.label, plot_configuration=pc)