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
import matplotlib.pyplot as plt
from attrs import define, field

from analyzer.utils.structure_tools import commonDict, dictToDot, dotFormat
from .processors import BasePostprocessor
from .detection_plots import sum_histograms, _hist1d_arrays, split_ext
from .GP_core import (predict_window, poly_ftest, scan_windows, write_datacard, bin_masks, fom_label, eigen_modes,
                      write_shape_inputs, write_shape_datacard, write_binned_datacard, write_binned_datacard_multi, out_path,
                      make_pipeline_grid)


def _project(h, score_cut, mass_axis, aux_axis=None, aux_range=None):
    """Summed histogram -> (values, variances, mass edges, cut text).
    1D: used as is.  2D (mass, score): the score bins whose lower edge is >= score_cut are summed.
    3D (mass, aux, score), with aux_axis and aux_range=(lo, hi): additionally the aux bins in [lo, hi) are summed
    (lo/hi on bin edges; None = open end, which also takes the under/overflow bin, so 'm_HWW >= 120' keeps everything
    above the axis range)."""
    if h.ndim == 1:
        values, variances, edges = _hist1d_arrays(h)
        return values, variances, edges, ""
    if h.ndim not in (2, 3):
        raise RuntimeError(f"expected a 1D mass histogram, a 2D (mass, score) one or a 3D (mass, aux, score) one, got "
                           f"{h.ndim}D ({[a.name for a in h.axes]})")
    if score_cut is None:
        raise RuntimeError("2D/3D histogram given but score_cut is not set")
    if h.ndim == 2 and aux_axis is not None:
        raise RuntimeError("aux_axis needs a 3D (mass, aux, score) histogram")
    if h.ndim == 3 and (aux_axis is None or aux_range is None):
        raise RuntimeError("3D histogram given but hww_axis / the category range is not set")
    m_ax = mass_axis
    s_ax = ({0, 1} - {m_ax}).pop() if h.ndim == 2 else ({0, 1, 2} - {m_ax, aux_axis}).pop()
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
        aux_txt = f", {h.axes[aux_axis].name} in [{'-inf' if lo is None else f'{a_edges[j0]:g}'}, " \
                  f"{'inf' if hi is None else f'{a_edges[j1]:g}'})"
    v, w = v[tuple(sl)], w[tuple(sl)]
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
    ax.set_ylabel("weighted events / bin")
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
    label = "signal (SM ggHH, not fitted)" if f == 1.0 else f"signal x {f:g} (SM ggHH, not fitted)"
    ax.stairs(vals * f, edges, color="C2", lw=2.4, label=label, zorder=2)
    d = sig.get("diag")
    if not d or not d["b_win"] > 0:
        return []
    return [f"signal in SR: {d['s_win']:.3g} ({d['containment']:.0%} of all signal)",
            f"MC S/B = {d['s_win'] / d['b_win']:.2g}, S/sqrt(B) = {d['s_win'] / np.sqrt(d['b_win']):.2g}"]


def _draw_gp_plot(r, values, variances, sr, crs, mass_label, plot_range=None, sig=None):
    """GP prediction in the window against the MC (and the signal MC as a reference if sig is given)."""
    fig, ax = _base_axes(r, values, variances, sr, crs, mass_label, plot_range)
    sig_lines = _add_signal(ax, sig) if sig is not None else []
    rel = r["pred_err"] / r["pred"] if r["pred"] else 0.0
    cx, cm, csd = r["curve_x"], r["curve_mean"], r["curve_sd"]
    in_sr = (cx >= sr[0]) & (cx < sr[1])
    # band in the window = total prediction error (GP + jackknife) as a relative error, fully correlated across bins;
    # band over the control regions = GP posterior sd of the fitted curve
    err = np.where(in_sr, np.abs(cm) * rel, csd)
    ax.fill_between(cx, cm - err, cm + err, color="C1", alpha=0.4, label="uncertainty (window: GP + jackknife)", zorder=3)
    ax.plot(cx[~in_sr], cm[~in_sr], color="C1", lw=2, label="GP fit to the control regions", zorder=4)
    ax.plot(cx[in_sr], cm[in_sr], color="C1", lw=3, ls="--", label="GP prediction in the window", zorder=4)
    g = r["gof"]
    gof_txt = (f"CR fit: chi2/ndf = {g['chi2']:.1f}/{g['ndf']:.1f} = {g['chi2_ndf']:.2f}, p = {g['p']:.2g}"
               if g["ndf"] > 0 else f"CR fit: chi2 = {g['chi2']:.1f} (no dof left)")
    _finish_legend(ax, [gof_txt, f"SR predicted: {r['pred']:.3g} +/- {r['pred_err']:.2g}",
                        f"SR MC: {r['obs']:.3g} +/- {r['obs_err']:.2g}", f"pull: {r['pull']:+.1f}"] + sig_lines)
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
    _finish_legend(ax, head + ["SR predicted:"] + lines + sig_lines)
    return fig, ax


def makeGPBackgroundEstimate(group, common_meta, output_path, background_regex, sr, crs, plot_configuration=None,
                             mass_label="m_bb [GeV]", score_cut=None, mass_axis=0, smooth_variance=True, mean_model="exp",
                             ftest_max_degree=4, plot_range=None, signal_regex=None, scan_window=False,
                             scan_cr_width=50.0, scan_min_mass=50.0, scan_max_mass=250.0, scan_min_width=20.0,
                             scan_max_width=None, scan_fom="s_over_sqrtb", min_containment=0.7, max_cr_contam=0.05,
                             bkg_rel_unc=0.2, write_card=False, card_syst=None, write_shape_card=False,
                             shape_var_frac=0.999, shape_max_modes=3, card_binned=True, plot_signal=True,
                             signal_scale="auto", make_grid=True, grid_pipelines=None, grid_ncols=2,
                             fit_cards=(), aux_axis=None, aux_range=None, category=""):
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
    stem, ext = split_ext(output_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    meta = [x.metadata for x in group]
    P = lambda kind, suffix: out_path(stem, kind, suffix)      # png/, csv/, json/, datacard/{txt,json,root}/ subfolders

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

    r = predict_window(edges, values, variances, tuple(sr), [tuple(c) for c in crs], smooth_var=smooth_variance, mean=mean_model)

    print(f"\n=== GP sideband estimate [{common_meta.get('pipeline', '')}]{cut_txt}: SR {sr[0]:g}-{sr[1]:g}, "
          f"CR {', '.join(f'{a:g}-{b:g}' for a, b in crs)} ===\n"
          f"  predicted SR yield = {r['pred']:.4g} +/- {r['pred_err']:.3g}   "
          f"MC SR yield = {r['obs']:.4g} +/- {r['obs_err']:.3g}   pull = {r['pull']:+.2f}   "
          f"(sigma={r['sigma']:.3g}, ell={r['ell']:.3g} GeV)\n"
          f"  prediction error: GP {r['pred_err_gp']:.3g}, jackknife over CR bins {r['pred_err_jk']:.3g} "
          f"(total {r['pred_err']:.3g} = {r['pred_err'] / r['pred']:.1%})\n"
          f"  goodness of fit to the control bins: chi2 = {r['gof']['chi2']:.2f} for ndf = {r['gof']['ndf']:.2f} "
          f"(N = {r['gof']['n']} bins, 2 mean parameters, {r['gof']['edf']:.2f} effective GP parameters): "
          f"chi2/ndf = {r['gof']['chi2_ndf']:.2f}, p = {r['gof']['p']:.3g}")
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
        wr.writerow(["# covariance of window-bin background predictions (GP posterior + jackknife); units = (weighted events)^2"])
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
               f"blinded (observation = predicted background)\n"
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
                     f"blinded (observation = predicted background)\n"
                     f"BASIC FIT ({q['label']}{', selected by F-test' if q['selected'] else ''}) to control bins: "
                     f"chi2/ndf = {q['chi2']:.2f}/{q['ndf']:.0f}, p = {q['gof_p']:.3g}; "
                     f"{len(r['bin_mean'])} mass bins, {len(lam_f)} covariance modes hold {got_f:.4%} of the variance")
            write_binned_datacard(P("card_txt", f"_datacard_fit_{slug}.txt"), edges_w, q["bin_mean"],
                                  s_vals[r["sr_mask"]], s_vars[r["sr_mask"]], lam_f, V_f, extra_syst=syst,
                                  comment=cmt_f, tag=f"bkg_{slug}_mode")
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
    fig, ax = _draw_gp_plot(r, values, variances, sr, crs, mass_label, plot_range=plot_range, sig=sig_overlay)
    addCMSBits(ax, meta, extra_text=extra_text, plot_configuration=pc)
    saveFig(fig, P("png", ext), extension=pc.image_type)
    plt.close(fig)
    if ftr is not None:                                   # separate plot for the simple fits
        fig, ax = _draw_fit_plot(r, values, variances, sr, crs, mass_label, ftr, plot_range=plot_range, sig=sig_overlay)
        addCMSBits(ax, meta, extra_text=extra_text, plot_configuration=pc)
        saveFig(fig, P("png", f"_fits{ext}"), extension=pc.image_type)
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
                    g = make_pipeline_grid(name + tag, root, pipelines=grid_pipelines, ncols=grid_ncols, ext=ext)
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
    for name, rng in categories.items():
        lo, hi = (list(rng) + [None, None])[:2]
        r = makeGPBackgroundEstimate(group, common_meta, f"{stem}_{name}{ext}", aux_axis=aux_axis,
                                     aux_range=(lo, hi), category=name, **kw)
        if r is not None and r.get("_card") is not None:
            cards.append(r["_card"])
    if len(cards) >= 2:
        comb = out_path(stem, "card_txt", "_combined_datacard.txt")
        syst = cards[0]["extra_syst"]
        cmt = (f"{common_meta.get('pipeline', '')}; categories {', '.join(c['name'] for c in cards)} (aux axis ranges "
               f"{ {k: list(v) for k, v in categories.items()} }), same classifier cut; blinded\n"
               + "\n".join(f"{c['name']}: SR {c['sr'][0]:g}-{c['sr'][1]:g} GeV, {len(c['mean'])} bins, "
                           f"{len(c['lam'])} modes ({c['got']:.4%} of variance)" for c in cards))
        write_binned_datacard_multi(comb, cards, extra_syst=syst, comment=cmt)
        with open(out_path(stem, "card_json", "_combined_datacard.json"), "w") as f:
            json.dump(dict(categories=[dict(name=c["name"], sr=c["sr"], crs=c["crs"],
                                            signal=float(c["sig_diag"]["s_win"]),
                                            background=float(c["mean"].sum()),
                                            containment=float(c["sig_diag"]["containment"])) for c in cards]), f, indent=2)
        print(f"  combined datacard: {comb} ({len(cards)} categories, {sum(len(c['mean']) for c in cards)} bins)")
    elif kw.get("write_card"):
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
    write_shape_card: bool = False   # optional extra: shape datacard + ROOT file (GP mean = template, covariance modes = shape nuisances)
    hww_axis: int | None = None      # 3D input (mass, aux, score) with categories: which axis is the aux one (e.g. m_HWW)
    hww_categories: dict | None = None   # {name: [lo, hi]} ranges of that axis, same score cut in each; hi = null is open-ended.
    # One run then writes each category's plots/cards (<output>_<name>.*) and <output>_combined_datacard.txt.
    card_fits: List[str] | None = field(factory=list)
    # which simple sideband fits also get a datacard (needs write_datacard): "linear" (ax+b), "selected" (F-test
    # winner), "exp", "poly<d>", or "all". File: datacard/txt/<name>_datacard_fit_<fit>.txt. Default: none.
    shape_var_frac: float = 0.999    # keep the fewest covariance modes holding this fraction of the variance ...
    shape_max_modes: int = 3         # ... but at most this many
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
            max_cr_contam=self.max_cr_contam, bkg_rel_unc=self.bkg_rel_unc, write_card=self.write_datacard,
            card_syst=self.card_syst, write_shape_card=self.write_shape_card,
            shape_var_frac=self.shape_var_frac, shape_max_modes=self.shape_max_modes,
            card_binned=self.card_binned, plot_signal=self.plot_signal, signal_scale=self.signal_scale,
            make_grid=self.make_grid, grid_pipelines=self.grid_pipelines, grid_ncols=self.grid_ncols,
            fit_cards=tuple(self.card_fits or ()),
        )
        if self.hww_categories:
            if self.hww_axis is None:
                raise ValueError("hww_categories needs hww_axis (which axis of the 3D histogram is the aux one)")
            yield ft.partial(makeGPBackgroundCategories, group, common_meta, output_path,
                             {str(k): v for k, v in self.hww_categories.items()}, self.hww_axis, **kw)
        else:
            yield ft.partial(makeGPBackgroundEstimate, group, common_meta, output_path, **kw)