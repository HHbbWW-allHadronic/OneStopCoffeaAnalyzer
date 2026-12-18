"""Sideband Gaussian-process estimate of a background yield in a blinded window.

Pure numpy/scipy (no OSCA objects) so it can be unit-tested on its own.

Model: bin contents y_i with variances v_i (weighted histogram, v_i = sum w^2) in the control-region
bins are fit with
    y(x) = m(x) + f(x),   m = exp(a + b x) (default; 'linear' optional), f ~ GP(0, sigma^2 exp(-(x-x')^2 / (2 ell^2))),   noise = v_i
(sigma, ell) maximise the log marginal likelihood. The posterior of y at the signal-region bins gives the
predicted window yield and its uncertainty.

Limits worth knowing:
  * the mean is fit by weighted least squares and is NOT marginalised, so its own uncertainty is not in the
    posterior (mean_cov=True adds it); and (sigma, ell) are point estimates unless marginalize_hyper=True (when the
    likelihood is flat in sigma the best sigma sits on its lower bound and the posterior error collapses);
  * an RBF kernel gives a smooth interpolation: a localised bump inside the window that the sidebands do
    not show cannot be predicted. That is the sculpting failure mode, and the closure test exposes it;
  * control-bin variances are smoothed by default (smooth_variance) to avoid the low bias of a fit whose noise
    follows the observed bin content; the quoted error then also ignores the uncertainty of that smoothing;
  * signal leaking into the sidebands is NOT modelled here (MC background only for now).
"""
import os
import re
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, least_squares
from scipy.stats import f as _fdist, chi2 as _chi2dist


def _rbf(x1, x2, sigma, ell):
    d = x1[:, None] - x2[None, :]
    return sigma ** 2 * np.exp(-0.5 * (d / ell) ** 2)


def bin_masks(edges, sr, crs):
    """Bin masks from bin centres. sr = (lo, hi); crs = [(lo, hi), ...]. A bin belongs to a range if its
    centre is in [lo, hi). Raises if a range does not line up with bin edges (a bin would be split)."""
    edges = np.asarray(edges, float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for lo, hi in [sr] + list(crs):
        for x in (lo, hi):
            if np.min(np.abs(edges - x)) > 1e-6 * max(edges[-1] - edges[0], 1.0):
                raise ValueError(f"range edge {x:g} is not a bin edge; rebin so the SR/CR edges line up")
    in_range = lambda lo, hi: (centers >= lo) & (centers < hi)
    sr_mask = in_range(*sr)
    cr_mask = np.zeros_like(sr_mask)
    for lo, hi in crs:
        cr_mask |= in_range(lo, hi)
    if (sr_mask & cr_mask).any():
        raise ValueError("signal region and control regions overlap")
    return centers, sr_mask, cr_mask


def smooth_variance(x, y, var):
    """Replace per-bin variances (sum w^2) by r * yhat(x): r = sum(var)/sum(y) is the pooled weight scale and
    yhat a smooth (unweighted quadratic) fit of the bins. Variances that follow the observed bin content bias a
    weighted fit LOW when bins have few effective events (a downward fluctuation also gets a small variance, so a
    heavier weight). On a toy with ~8 effective events per bin this took the bias from -23% to ~0."""
    x, y, var = (np.asarray(a, float) for a in (x, y, var))
    if y.sum() <= 0 or var.sum() <= 0 or len(x) < 4:
        return var
    r = var.sum() / y.sum()
    yhat = np.polyval(np.polyfit(x, y, 2), x)
    return r * np.clip(yhat, 0.05 * y.mean(), None)


def _exp_mean(x, y, v):
    """Weighted least-squares fit of m(x) = exp(a + b (x - xm)) to the control bins; returns a callable or None
    (None if the bins are not positive enough to start the fit)."""
    xm = x.mean()
    ok = y > 0
    if ok.sum() < 3:
        return None
    b0, a0 = np.polyfit(x[ok] - xm, np.log(y[ok]), 1)
    res = least_squares(lambda p: (y - np.exp(p[0] + p[1] * (x - xm))) / np.sqrt(v), [a0, b0])
    fn = lambda xx: np.exp(res.x[0] + res.x[1] * (np.asarray(xx, float) - xm))
    fn.params, fn.xm = res.x, xm
    try:                                    # covariance of (a, b): residuals are already divided by sigma, so cov = (J^T J)^-1
        fn.cov = np.linalg.inv(res.jac.T @ res.jac)
    except np.linalg.LinAlgError:
        fn.cov = None
    return fn


def gp_predict(x_cr, y_cr, var_cr, x_sr, ell_bounds=(15.0, 300.0), n_starts=8, seed=0, smooth_var=True, mean="exp",
               x_eval=None, mean_cov=False, marginalize_hyper=False, sigma_bounds=(1e-3, 10.0), n_grid=(36, 14)):
    """Fit the GP to the control bins; return dict with the posterior mean/cov at x_sr (in original units).
    smooth_var=True uses smooth_variance() for the control-bin noise (recommended for weighted MC).
    mean="exp" (default) uses an exponential m(x) = exp(a + b x) as the prior mean, "linear" a straight line;
    the GP then models what is left over. A falling spectrum is convex, so a straight line between two sidebands
    overshoots inside the window.

    marginalize_hyper=False (default): the posterior is conditional on the single best (sigma, ell) (maximum of the log
    marginal likelihood). True: the posterior is AVERAGED over a log-spaced grid of (sigma, ell) (n_grid points in each,
    within sigma_bounds / ell_bounds), each point weighted by exp(-nll) with a log-uniform prior. The mean of the mixture is
    the weighted mean; its covariance is the weighted mean of the covariances plus the weighted spread of the means. This is
    still the GP posterior, but it includes the uncertainty of its own hyperparameters: when the likelihood is nearly flat
    in sigma (the data do not need a GP term) the point estimate sits on the lower bound and the posterior error collapses
    (0.2% on a toy whose true spread is 5%); the average does not. The (sigma, ell) returned stay the best-fit values;
    sigma_eff / ell_eff are the weighted means."""
    x_cr, y_cr, var_cr, x_sr = (np.asarray(a, float) for a in (x_cr, y_cr, var_cr, x_sr))
    if smooth_var:
        var_cr = smooth_variance(x_cr, y_cr, var_cr)
    scale = float(np.max(np.abs(y_cr))) or 1.0
    y = y_cr / scale
    v = var_cr / scale ** 2
    pos = v[v > 0]
    if pos.size == 0:
        raise ValueError("all control-region variances are zero")
    v = np.where(v > 0, v, pos.min())          # empty bins: give them the smallest non-zero variance

    xm = x_cr.mean()
    W = 1.0 / v
    mfun = _exp_mean(x_cr, y, v) if mean == "exp" else None
    if mfun is not None:
        m_cr, m_sr = mfun(x_cr), mfun(x_sr)
    else:                                       # straight-line mean (also the fallback for "exp")
        A = np.vstack([np.ones_like(x_cr), x_cr - xm]).T
        coef = np.linalg.solve(A.T @ (W[:, None] * A), A.T @ (W * y))
        m_cr = A @ coef
        m_sr = np.vstack([np.ones_like(x_sr), x_sr - xm]).T @ coef
    r = y - m_cr

    def nll(theta):
        sigma, ell = np.exp(theta)
        K = _rbf(x_cr, x_cr, sigma, ell) + np.diag(v)
        try:
            L = np.linalg.cholesky(K + 1e-10 * np.eye(len(K)))
        except np.linalg.LinAlgError:
            return 1e30
        a = np.linalg.solve(L.T, np.linalg.solve(L, r))
        return 0.5 * r @ a + np.log(np.diag(L)).sum()

    rng = np.random.default_rng(seed)
    bounds = [(np.log(sigma_bounds[0]), np.log(sigma_bounds[1])), (np.log(ell_bounds[0]), np.log(ell_bounds[1]))]
    best = None
    for _ in range(n_starts):
        t0 = [rng.uniform(*bounds[0]), rng.uniform(*bounds[1])]
        res = minimize(nll, t0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    sigma, ell = np.exp(best.x)

    K = _rbf(x_cr, x_cr, sigma, ell) + np.diag(v)
    Ks = _rbf(x_sr, x_cr, sigma, ell)
    Kss = _rbf(x_sr, x_sr, sigma, ell)
    Kinv_r = np.linalg.solve(K, r)
    post_mean = m_sr + Ks @ Kinv_r
    cov = Kss - Ks @ np.linalg.solve(K, Ks.T)
    marg = None
    if marginalize_hyper:
        xe_ = None if x_eval is None else np.asarray(x_eval, float)
        sg = np.exp(np.linspace(np.log(sigma_bounds[0]), np.log(sigma_bounds[1]), int(n_grid[0])))
        lg = np.exp(np.linspace(np.log(ell_bounds[0]), np.log(ell_bounds[1]), int(n_grid[1])))
        nl, mus, covs, cmu, csd2, sg_l, lg_l = [], [], [], [], [], [], []
        if xe_ is not None:
            m_ev_ = mfun(xe_) if mfun is not None else np.vstack([np.ones_like(xe_), xe_ - xm]).T @ coef
        for s_ in sg:
            for l_ in lg:
                K_ = _rbf(x_cr, x_cr, s_, l_) + np.diag(v)
                try:
                    L_ = np.linalg.cholesky(K_ + 1e-10 * np.eye(len(K_)))
                except np.linalg.LinAlgError:
                    continue
                a_ = np.linalg.solve(L_.T, np.linalg.solve(L_, r))
                nl.append(0.5 * r @ a_ + np.log(np.diag(L_)).sum())
                sg_l.append(s_); lg_l.append(l_)
                Ks_ = _rbf(x_sr, x_cr, s_, l_)
                mus.append(m_sr + Ks_ @ a_)
                covs.append(_rbf(x_sr, x_sr, s_, l_) - Ks_ @ np.linalg.solve(K_, Ks_.T))
                if xe_ is not None:
                    Ke_ = _rbf(xe_, x_cr, s_, l_)
                    cmu.append(m_ev_ + Ke_ @ a_)
                    csd2.append(s_ ** 2 - np.einsum("ij,ji->i", Ke_, np.linalg.solve(K_, Ke_.T)))
        nl = np.array(nl)
        w = np.exp(-(nl - nl.min())); w /= w.sum()
        mus, covs = np.array(mus), np.array(covs)
        mbar = (w[:, None] * mus).sum(0)
        dm = mus - mbar
        post_mean = mbar
        cov = (w[:, None, None] * covs).sum(0) + (w[:, None] * dm).T @ dm
        marg = {"sigma_eff": float((w * np.array(sg_l)).sum()), "ell_eff": float((w * np.array(lg_l)).sum())}
        if xe_ is not None:
            cmu, csd2 = np.array(cmu), np.array(csd2)
            cbar = (w[:, None] * cmu).sum(0)
            marg["curve_mean"] = cbar
            marg["curve_sd2"] = (w[:, None] * (np.clip(csd2, 0.0, None) + (cmu - cbar) ** 2)).sum(0)
    if mean_cov and mfun is not None and getattr(mfun, "cov", None) is not None:
        # uncertainty of the exponential mean's two parameters (a, b), propagated to the window bins. The GP posterior is
        # conditional on the mean parameters and does not include it. Added to the GP covariance (small double count of the GP part, conservative).
        a_, b_ = mfun.params
        m_ = mfun(x_sr)
        G = np.vstack([m_, m_ * (x_sr - mfun.xm)]).T          # d m / d (a, b)
        cov = cov + G @ mfun.cov @ G.T
    res = {"mean": post_mean * scale, "cov": cov * scale ** 2, "sigma": sigma, "ell": ell, "mean_cr_fit": None}
    if marg is not None:
        res["sigma_eff"], res["ell_eff"] = marg["sigma_eff"], marg["ell_eff"]
    # goodness of fit of the GP to the control bins: chi2 = sum (y - fit)^2 / v with the same (smoothed) variances the
    # fit used; ndf = N - 2 (mean parameters) - tr(K_f K^-1), the effective number of parameters of the GP part
    Kf = _rbf(x_cr, x_cr, sigma, ell)
    fit_cr = m_cr + Kf @ Kinv_r
    chi2 = float(np.sum((y - fit_cr) ** 2 / v))
    edf = float(np.trace(np.linalg.solve(K, Kf)))
    ndf = len(y) - 2 - edf
    res["gof"] = {"chi2": chi2, "ndf": float(ndf), "edf": edf, "n": int(len(y)),
                  "chi2_ndf": chi2 / ndf if ndf > 0 else float("nan"),
                  "p": float(_chi2dist.sf(chi2, ndf)) if ndf > 0 else float("nan")}
    if x_eval is not None:                      # the fitted curve at arbitrary x (control regions AND window), for plotting
        xe = np.asarray(x_eval, float)
        m_ev = mfun(xe) if mfun is not None else np.vstack([np.ones_like(xe), xe - xm]).T @ coef
        Ke = _rbf(xe, x_cr, sigma, ell)
        sd2 = sigma ** 2 - np.einsum("ij,ji->i", Ke, np.linalg.solve(K, Ke.T))
        res.update(curve_x=xe, curve_mean=(m_ev + Ke @ Kinv_r) * scale, curve_sd=np.sqrt(np.clip(sd2, 0.0, None)) * scale)
        if marg is not None and "curve_mean" in marg:      # the fit curve and its band averaged over (sigma, ell) as well
            res.update(curve_mean=marg["curve_mean"] * scale, curve_sd=np.sqrt(np.clip(marg["curve_sd2"], 0.0, None)) * scale)
    return res


def predict_window(edges, values, variances, sr, crs, jackknife=True, **kw):
    """Sideband estimate for the window. Returns the predicted yield with its uncertainty, and (for MC closure)
    the observed yield in the window and the pull.

    pred_err combines the GP posterior error with a leave-one-bin-out jackknife over the control bins
    (jackknife=True): a few control bins with huge MC weights can pull the fit, and the jackknife spread shows
    how much the prediction depends on any single bin. pred_err_gp and pred_err_jk are returned separately."""
    values, variances = np.asarray(values, float), np.asarray(variances, float)
    centers, sr_mask, cr_mask = bin_masks(edges, sr, crs)
    x_cr, y_cr, v_cr, x_sr = centers[cr_mask], values[cr_mask], variances[cr_mask], centers[sr_mask]
    # fitted curve on a 1 GeV grid over the whole span of control regions + window (fit uses the control bins only)
    xg = np.arange(min(lo for lo, _ in crs), max(hi for _, hi in crs) + 1e-9, 1.0)
    out = gp_predict(x_cr, y_cr, v_cr, x_sr, x_eval=xg, **kw)
    ones = np.ones(sr_mask.sum())
    pred = float(out["mean"].sum())
    err_gp = float(np.sqrt(max(ones @ out["cov"] @ ones, 0.0)))
    err_jk = 0.0
    cov_jk = np.zeros_like(out["cov"])
    if jackknife and len(x_cr) > 6:
        kw_j = dict(kw); kw_j["n_starts"] = min(kw.get("n_starts", 8), 3)
        preds = []                                  # per-window-bin prediction of every leave-one-out refit
        for i in range(len(x_cr)):
            keep = np.arange(len(x_cr)) != i
            try:
                preds.append(gp_predict(x_cr[keep], y_cr[keep], v_cr[keep], x_sr, **kw_j)["mean"])
            except Exception:
                pass
        if len(preds) > 2:
            P = np.array(preds)
            d = P - P.mean(axis=0)
            cov_jk = (len(P) - 1) / len(P) * d.T @ d    # jackknife covariance of the window-bin predictions
            err_jk = float(np.sqrt(max(ones @ cov_jk @ ones, 0.0)))
    cov_total = out["cov"] + cov_jk                 # sum over all entries = pred_err**2
    pred_err = float(np.hypot(err_gp, err_jk))
    obs = float(values[sr_mask].sum())
    obs_err = float(np.sqrt(variances[sr_mask].sum()))
    return {"pred": pred, "pred_err": pred_err, "pred_err_gp": err_gp, "pred_err_jk": err_jk,
            "obs": obs, "obs_err": obs_err,
            "pull": (pred - obs) / np.hypot(pred_err, obs_err),
            "bin_mean": out["mean"], "bin_cov": out["cov"], "bin_cov_jk": cov_jk, "bin_cov_total": cov_total,
            "centers": centers,
            "sr_mask": sr_mask, "cr_mask": cr_mask, "sigma": out["sigma"], "ell": out["ell"],
            "curve_x": out["curve_x"], "curve_mean": out["curve_mean"], "curve_sd": out["curve_sd"],
            "gof": out["gof"]}


def poly_ftest(edges, values, variances, sr, crs, max_degree=4, smooth_var=True, alpha=0.05):
    """Simple parametric fits of the control-region bins plus an F-test on the polynomial order.

    Fits y(x) = sum_k c_k x^k for degree 0..max_degree (degree 1 is the plain a*x + b) by weighted least squares
    (weights 1/v, v the smoothed variance if smooth_var), and an exponential exp(a + b x) for comparison.
    For nested polynomials d -> d+1:
        F = [(chi2_d - chi2_{d+1}) / 1] / [chi2_{d+1} / ndf_{d+1}],   p = P(F_{1, ndf_{d+1}} > F)
    The selected degree is the lowest d whose step to d+1 is NOT significant (p > alpha); if every step is
    significant the highest degree is taken. Every fit is extrapolated to the window: the predicted yield error
    comes from the parameter covariance, scaled by max(1, chi2/ndf) when the fit is poor.
    Caveat: the F-test assumes Gaussian bins with errors known up to a common factor; heavy MC weights break that."""
    values, variances = np.asarray(values, float), np.asarray(variances, float)
    centers, sr_mask, cr_mask = bin_masks(edges, sr, crs)
    x, y, v = centers[cr_mask], values[cr_mask], variances[cr_mask]
    xs_all = centers[sr_mask]
    if smooth_var:
        v = smooth_variance(x, y, v)
    pos = v[v > 0]
    v = np.where(v > 0, v, pos.min() if pos.size else 1.0)
    W = 1.0 / v
    n = len(x)
    xm, half = x.mean(), 0.5 * (x.max() - x.min())
    sc = lambda xx: (np.asarray(xx, float) - xm) / half          # scaled to about [-1, 1] for conditioning
    obs = float(values[sr_mask].sum())
    obs_err = float(np.sqrt(variances[sr_mask].sum()))
    rows = []

    def finish(kind, label, npar, chi2, pred, perr, slug="", bin_mean=None, bin_cov=None):
        ndf = n - npar
        rows.append({"kind": kind, "label": label, "slug": slug, "npar": npar, "chi2": chi2, "ndf": ndf,
                     "bin_mean": bin_mean, "bin_cov": bin_cov,
                     "chi2_ndf": chi2 / ndf if ndf > 0 else float("nan"),
                     "gof_p": float(_chi2dist.sf(chi2, ndf)) if ndf > 0 else float("nan"),
                     "pred": pred, "pred_err": perr, "pull": (pred - obs) / np.hypot(perr, obs_err),
                     "F": float("nan"), "F_p": float("nan"), "selected": False})

    coefs = {}
    for d in range(0, max_degree + 1):
        if d + 1 >= n:
            break
        A = np.vander(sc(x), d + 1, increasing=True)
        cov = np.linalg.inv(A.T @ (W[:, None] * A))
        c = cov @ (A.T @ (W * y))
        chi2 = float(np.sum(W * (y - A @ c) ** 2))
        ndf = n - (d + 1)
        scale = max(1.0, chi2 / ndf) if ndf > 0 else 1.0
        As = np.vander(sc(xs_all), d + 1, increasing=True)
        ones = np.ones(len(xs_all))
        bcov = As @ cov @ As.T * scale                              # covariance of the window-bin predictions
        perr = float(np.sqrt(max(ones @ bcov @ ones, 0.0)))
        finish("poly", f"poly deg {d}" + (" (ax+b)" if d == 1 else ""), d + 1, chi2, float((As @ c).sum()), perr,
               slug=f"poly{d}", bin_mean=As @ c, bin_cov=bcov)
        coefs[d] = c
    polys = [r_ for r_ in rows if r_["kind"] == "poly"]
    for i in range(1, len(polys)):                                   # F-test of step (d-1) -> d, stored on row d
        lo, hi = polys[i - 1], polys[i]
        if hi["ndf"] > 0 and hi["chi2"] > 0:
            F = (lo["chi2"] - hi["chi2"]) / (hi["chi2"] / hi["ndf"])
            hi["F"], hi["F_p"] = float(F), float(_fdist.sf(F, 1, hi["ndf"]))
    sel = len(polys) - 1
    for i in range(len(polys) - 1):                                  # lowest degree whose next step is not significant
        if not (polys[i + 1]["F_p"] <= alpha):
            sel = i
            break
    polys[sel]["selected"] = True
    # exponential, for comparison (not nested in the polynomials, so no F-test)
    try:
        ok = y > 0
        b0, a0 = np.polyfit(sc(x)[ok], np.log(y[ok]), 1, w=y[ok] / np.sqrt(v[ok]))
        res = least_squares(lambda p: (y - np.exp(p[0] + p[1] * sc(x))) * np.sqrt(W), [a0, b0])
        cov = np.linalg.inv(res.jac.T @ res.jac)
        chi2 = float(np.sum(res.fun ** 2)); ndf = n - 2
        scale = max(1.0, chi2 / ndf)
        m_s = np.exp(res.x[0] + res.x[1] * sc(xs_all))
        Jb = np.vstack([m_s, m_s * sc(xs_all)]).T                  # d(bin prediction)/d(parameter), one row per bin
        bcov = Jb @ cov @ Jb.T * scale
        perr = float(np.sqrt(max(bcov.sum(), 0.0)))
        finish("exp", "exponential", 2, chi2, float(m_s.sum()), perr, slug="exp", bin_mean=m_s, bin_cov=bcov)
        exp_curve = lambda xx: np.exp(res.x[0] + res.x[1] * sc(xx))
    except Exception:
        exp_curve = None
    curves = {d: (lambda xx, c=c: np.polyval(c[::-1], sc(xx))) for d, c in coefs.items()}
    return {"rows": rows, "selected_degree": sel, "curves": curves, "exp_curve": exp_curve, "alpha": alpha,
            "n_cr": n, "obs": obs, "obs_err": obs_err}


def eigen_modes(cov, frac=0.999, max_modes=3):
    """Leading eigenmodes of a covariance matrix: cov ~ sum_k lam_k v_k v_k^T. Keeps the fewest modes that hold
    `frac` of the total variance (at most max_modes). Eigenvector signs are fixed so each sums to >= 0."""
    C = 0.5 * (np.asarray(cov, float) + np.asarray(cov, float).T)
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    lam, V = np.clip(lam[order], 0.0, None), V[:, order]
    if lam.sum() <= 0:
        return lam[:0], V[:, :0], 0.0
    cum = np.cumsum(lam) / lam.sum()
    k = int(np.clip(np.searchsorted(cum, frac) + 1, 1, min(max_modes, len(lam))))
    lam, V = lam[:k], V[:, :k]
    V = V * np.where(V.sum(axis=0) < 0, -1.0, 1.0)
    return lam, V, float(cum[k - 1])


def write_binned_datacard_multi(path, cats, extra_syst=None, comment="", tag="bkg_gp_mode"):
    """Text datacard with one Combine bin (channel) per mass bin, for one or several categories.

    cats = list of dicts {name, edges_w, mean, sig, sig_var, lam, V}; `name` may be "" (single category: exactly the
    card write_binned_datacard always wrote). With a name, every bin is called <name>_mbb<lo>_<hi>, and the per-category
    nuisances (covariance modes, signal MC statistics) carry the name too, so categories are independent. Nuisances in
    extra_syst keep ONE name across categories: they are fully correlated (lumi, cross section, ...).

    background rate per bin = prediction mean; signal rate per bin = signal MC. The prediction covariance enters as one
    shared nuisance per leading eigenmode k (same name in every bin of a category, so correlated across its bins): in
    bin i it is a log-normal with kappa = 1 + sqrt(lam_k) v_ki / mean_i. Signal MC statistics: an independent
    log-normal per bin. extra_syst = {name: (signal_kappa or None, background_kappa or None)} applied to every bin.
    Blinded: observation per bin = predicted background; run with `--run blind` or `-t -1`."""
    blocks, off = [], 0
    for c in cats:
        mean = np.asarray(c["mean"], float)
        edges_w = np.asarray(c["edges_w"], float)
        n = len(mean)
        nm = c.get("name") or ""
        pre = f"{nm}_" if nm else ""
        bins = [f"{pre}mbb{int(round(edges_w[i]))}_{int(round(edges_w[i + 1]))}" for i in range(n)]
        if nm:                                    # bkg_gp_mode -> bkg_gp_<name>_mode
            ntag = tag.replace("_mode", f"_{nm}_mode") if "_mode" in tag else f"{tag}{nm}_"
        else:
            ntag = tag
        sig_ = np.asarray(c["sig"], float)
        sigv_ = np.asarray(c["sig_var"], float)
        # A bin with no expected events at all (background <= ~0 AND no signal) makes Combine's model pdf exactly 0
        # ("top-level p.d.f not greater than zero", modelObs_s = 0) and the fit fails: such bins carry no information
        # and are dropped. Bins with signal but a non-positive background get a tiny positive floor instead.
        keep = (mean > 1e-9) | (sig_ > 0)
        if not keep.all():
            print(f"[write_binned_datacard_multi] category {nm or '-'}: dropped {int((~keep).sum())} of {n} bins "
                  f"with zero expected signal and background")
        if not keep.any():
            print(f"[write_binned_datacard_multi] category {nm or '-'}: NO usable bins, category left out of the card")
            continue
        Vk = np.asarray(c["V"], float)
        cc = dict(c)
        cc["V"] = Vk[keep, :] if Vk.ndim == 2 and Vk.shape[0] == n else Vk
        mean_k = np.where(mean[keep] > 1e-9, mean[keep], 1e-6)
        blocks.append(dict(c=cc, mean=mean_k, sig=sig_[keep], sig_var=sigv_[keep],
                           n=int(keep.sum()), bins=[b_ for b_, k_ in zip(bins, keep) if k_], off=off, ntag=ntag))
        off += int(keep.sum())
    N = off
    names = [b_ for blk in blocks for b_ in blk["bins"]]
    sep = "-" * 80
    lines = [f"imax {N}  number of channels (one per mass bin)", "jmax 1  number of backgrounds",
             "kmax *  number of nuisance parameters"]
    if comment:
        lines += [f"# {c_}" for c_ in str(comment).splitlines()]
    all_mean = np.concatenate([blk["mean"] for blk in blocks])
    all_sig = np.concatenate([blk["sig"] for blk in blocks])
    lines += [sep, "bin          " + " ".join(names), "observation  " + " ".join(f"{m:.6g}" for m in all_mean), sep,
              "bin          " + " ".join(f"{nm_} {nm_}" for nm_ in names),
              "process      " + " ".join("signal background" for _ in names),
              "process      " + " ".join("0 1" for _ in names),
              "rate         " + " ".join(f"{max(s_, 0.0):.6g} {m:.6g}" for s_, m in zip(all_sig, all_mean)), sep]
    for blk in blocks:
        lam, V, mean = np.asarray(blk["c"]["lam"], float), np.asarray(blk["c"]["V"], float), blk["mean"]
        for k in range(len(lam)):
            d = np.sqrt(lam[k]) * V[:, k]
            cells = ["-  -"] * N
            for i in range(blk["n"]):
                if mean[i] > 0:
                    cells[blk["off"] + i] = f"-  {max(1.0 + d[i] / mean[i], 1e-3):.5f}"
            lines.append(f"{blk['ntag']}{k + 1:<2d} lnN  " + "  ".join(cells))
    for blk in blocks:
        for i in range(blk["n"]):
            if blk["sig"][i] > 0 and blk["sig_var"][i] > 0:
                cells = ["-  -"] * N
                cells[blk["off"] + i] = f"{1.0 + np.sqrt(blk['sig_var'][i]) / blk['sig'][i]:.5f}  -"
                lines.append(f"sig_mc_stat_{blk['bins'][i]} lnN  " + "  ".join(cells))
    for name, (ks, kb) in (extra_syst or {}).items():
        fmt = lambda k: "-" if k is None else f"{k:.5f}"
        lines.append(f"{name} lnN  " + "  ".join(f"{fmt(ks)}  {fmt(kb)}" for _ in range(N)))
    text = "\n".join(lines) + "\n"
    with open(path, "w") as fh:
        fh.write(text)
    return text


def write_binned_datacard(path, edges_w, mean, sig, sig_var, lam, V, extra_syst=None, comment="", tag="bkg_gp_mode",
                          cat=""):
    """One-category version of write_binned_datacard_multi (see there). cat="" keeps the plain names; a category name
    prefixes the bin and nuisance names."""
    return write_binned_datacard_multi(path, [dict(name=cat, edges_w=edges_w, mean=mean, sig=sig, sig_var=sig_var,
                                                   lam=lam, V=V)], extra_syst=extra_syst, comment=comment, tag=tag)


def write_shape_inputs(root_path, edges_w, mean, sig, lam, V, tag="bkg_gp_mode"):
    """ROOT file for a Combine shape analysis in the window: data_obs (= predicted background, blinded), signal,
    background (the GP mean) and, per eigenmode k of the covariance, background_<tag><k>Up/Down = mean +/- sqrt(lam_k) v_k.
    Returns the nuisance names."""
    import uproot
    mean = np.asarray(mean, float)
    names = []
    with uproot.recreate(str(root_path)) as f:
        f["data_obs"] = (mean, np.asarray(edges_w, float))
        f["signal"] = (np.asarray(sig, float), np.asarray(edges_w, float))
        f["background"] = (mean, np.asarray(edges_w, float))
        for k in range(len(lam)):
            d = np.sqrt(lam[k]) * V[:, k]
            nm = f"{tag}{k + 1}"
            f[f"background_{nm}Up"] = (np.clip(mean + d, 1e-9, None), np.asarray(edges_w, float))
            f[f"background_{nm}Down"] = (np.clip(mean - d, 1e-9, None), np.asarray(edges_w, float))
            names.append(nm)
    return names


def write_shape_datacard(path, root_name, mode_names, bin_name="SR", comment=""):
    """Shape datacard for the file written by write_shape_inputs. Keep the ROOT file next to the card and run
    Combine from that directory. Blinded: data_obs = predicted background, so use `--run blind` or `-t -1`.
    The GP + jackknife uncertainty enters ONLY through the mode nuisances (no extra lnN for it)."""
    lines = ["imax 1  number of channels", "jmax 1  number of backgrounds", "kmax *  number of nuisance parameters"]
    if comment:
        lines += [f"# {c}" for c in str(comment).splitlines()]
    sep = "-" * 70
    lines += [sep,
              f"shapes data_obs    {bin_name} {root_name} data_obs",
              f"shapes signal      {bin_name} {root_name} signal",
              f"shapes background  {bin_name} {root_name} background background_$SYSTEMATIC",
              sep, f"bin          {bin_name}", "observation  -1", sep,
              f"bin          {bin_name:12s} {bin_name}", f"process      {'signal':12s} background",
              f"process      {'0':12s} 1", f"rate         {'-1':12s} -1", sep]
    lines += [f"{nm:15s} shape  {'-':12s} 1" for nm in mode_names]
    text = "\n".join(lines) + "\n"
    with open(path, "w") as fh:
        fh.write(text)
    return text


def fom_label(fom, bkg_rel_unc, mathtext=False):
    """Human-readable formula of the scan's figure of merit (what is actually computed, with the numbers)."""
    if fom == "s_over_b":
        return r"$S/B$" if mathtext else "S/B"
    if bkg_rel_unc and bkg_rel_unc > 0:
        return (rf"$S/\sqrt{{B + ({bkg_rel_unc:g}\,B)^2}}$" if mathtext else f"S/sqrt(B + ({bkg_rel_unc:g}*B)^2)")
    return r"$S/\sqrt{B}$" if mathtext else "S/sqrt(B)"


def _uniform_width(edges):
    w = np.diff(np.asarray(edges, float))
    if len(w) == 0 or not np.allclose(w, w[0], rtol=1e-6, atol=1e-9):
        raise ValueError("the window scan needs uniform mass bins")
    return float(w[0])


def scan_windows(edges, sig_vals, bkg_vals, cr_width=50.0, min_mass=None, max_mass=None, min_containment=0.7,
                 max_cr_contam=0.05, min_width=20.0, max_width=None, fom="s_over_sqrtb", bkg_rel_unc=0.2):
    """Scan signal-window edges [lo, hi] (on bin edges) and pick the best one.

    For every candidate window the control regions are the two bands of width cr_width just outside it
    ([lo-cr_width, lo] and [hi, hi+cr_width]), kept inside [min_mass, max_mass]. Quantities per window (MC):
      containment = S_window / S_total        (fraction of all signal inside the window)
      cr_contam   = S_CR / B_CR               (signal in the control regions relative to background there; the
                                               sidebands are treated as pure background, so this must be small)
      fom         = S / sqrt(B + (bkg_rel_unc * B)^2)   for "s_over_sqrtb"   (statistical + a relative background
                    uncertainty; bkg_rel_unc ~ the GP error, 0.1-0.3 at our closure; 0 gives plain S/sqrt(B)), or
                    S / B                                for "s_over_b".
    With a large B the uncertainty term dominates and fom ~ S / (bkg_rel_unc * B), i.e. S/B up to a constant.
    A window is allowed if containment >= min_containment and cr_contam <= max_cr_contam; the best allowed window
    maximises fom (None if no window is allowed). Plain S/B alone is maximised by the narrowest window, so then the
    answer is pinned to the containment requirement.
    B in the window is the MC background (noisy where a few heavy-weight events dominate)."""
    edges = np.asarray(edges, float)
    s = np.asarray(sig_vals, float)
    b = np.asarray(bkg_vals, float)
    n = len(s)
    if len(b) != n or len(edges) != n + 1:
        raise ValueError("edges, signal and background histograms do not match")
    bw = _uniform_width(edges)
    ncr = max(int(round(cr_width / bw)), 1)
    nmin = max(int(np.ceil(min_width / bw - 1e-9)), 1)
    nmax = n if max_width is None else int(np.floor(max_width / bw + 1e-9))
    lo_lim = -np.inf if min_mass is None else float(min_mass)
    hi_lim = np.inf if max_mass is None else float(max_mass)
    cs = np.concatenate([[0.0], np.cumsum(s)])
    cb = np.concatenate([[0.0], np.cumsum(b)])
    s_tot = cs[-1]
    if s_tot <= 0:
        raise ValueError("the signal histogram is empty")
    shape = (n + 1, n + 1)
    grids = {k: np.full(shape, np.nan) for k in ("fom", "containment", "cr_contam")}
    ok_grid = np.zeros(shape, bool)
    rows = []
    for i in range(ncr, n):
        if edges[i - ncr] < lo_lim - 1e-9:
            continue
        for j in range(i + nmin, min(i + nmax, n - ncr) + 1):
            if edges[j + ncr] > hi_lim + 1e-9:
                break
            S, B = cs[j] - cs[i], cb[j] - cb[i]
            if B <= 0:
                continue
            S_cr = (cs[i] - cs[i - ncr]) + (cs[j + ncr] - cs[j])
            B_cr = (cb[i] - cb[i - ncr]) + (cb[j + ncr] - cb[j])
            contam = S_cr / B_cr if B_cr > 0 else np.inf
            cont = S / s_tot
            f = S / B if fom == "s_over_b" else S / np.sqrt(B + (bkg_rel_unc * B) ** 2)
            ok = bool(cont >= min_containment and contam <= max_cr_contam)
            grids["fom"][i, j], grids["containment"][i, j], grids["cr_contam"][i, j] = f, cont, contam
            ok_grid[i, j] = ok
            rows.append(dict(lo=round(float(edges[i]), 6), hi=round(float(edges[j]), 6), width=round(float(edges[j] - edges[i]), 6),
                             signal=float(S), background=float(B), s_over_b=float(S / B), fom=float(f),
                             containment=float(cont), cr_contam=float(contam), cr_signal_frac=float(S_cr / s_tot),
                             allowed=ok, i=i, j=j))
    allowed = [r for r in rows if r["allowed"]]
    best = None
    if allowed:
        best = max(allowed, key=lambda r: r["fom"])
        best = dict(best, sr=(best["lo"], best["hi"]),
                    crs=[(round(float(edges[best["i"] - ncr]), 6), best["lo"]), (best["hi"], round(float(edges[best["j"] + ncr]), 6))])
    return dict(best=best, rows=rows, grids=grids, allowed=ok_grid, edges=edges, n_allowed=len(allowed),
                params=dict(cr_width=cr_width, min_mass=min_mass, max_mass=max_mass, min_containment=min_containment,
                            max_cr_contam=max_cr_contam, min_width=min_width, max_width=max_width, fom=fom,
                            bkg_rel_unc=bkg_rel_unc))


def write_datacard(path, sig_yield, sig_rel_err, bkg_pred, bkg_err, extra_syst=None, bin_name="SR", comment=""):
    """Single-bin counting-experiment datacard for Combine.

    signal rate = sig_yield (MC, weights as they come out of the histograms; r scales this number), background rate
    = bkg_pred with a log-normal nuisance 1 + bkg_err/bkg_pred (GP + jackknife error), signal MC statistics as a
    log-normal. extra_syst = {name: (signal_kappa or None, background_kappa or None)} adds more lnN lines (lumi,
    etc.; supply the real numbers yourself). Blinded: the observation is set to the predicted background, so run
    with `combine -M AsymptoticLimits --run blind` or `-t -1` (the observation is then not used)."""
    rel_b = bkg_err / bkg_pred if bkg_pred > 0 else 0.0
    lines = ["imax 1  number of channels", "jmax 1  number of backgrounds", "kmax *  number of nuisance parameters"]
    if comment:
        lines += [f"# {c}" for c in str(comment).splitlines()]
    sep = "-" * 60
    lines += [sep, f"bin          {bin_name}", f"observation  {bkg_pred:.6g}", sep,
              f"bin          {bin_name:12s} {bin_name}", f"process      {'signal':12s} background",
              f"process      {'0':12s} 1", f"rate         {sig_yield:<12.6g} {bkg_pred:.6g}", sep,
              f"bkg_gp_estimate lnN  {'-':12s} {1.0 + rel_b:.5f}",
              f"sig_mc_stat     lnN  {1.0 + sig_rel_err:<12.5f} -"]
    for name, (ks, kb) in (extra_syst or {}).items():
        fmt = lambda k: "-" if k is None else f"{k:.5f}"
        lines.append(f"{name:15s} lnN  {fmt(ks):12s} {fmt(kb)}")
    text = "\n".join(lines) + "\n"
    with open(path, "w") as fh:
        fh.write(text)
    return text


# ---------------------------------------------------------------------------------------------------------------
# Output layout and the cross-pipeline summary grid
#   <root>/<pipeline>/png/            plots (GP fit, window scan, simple fits)
#   <root>/<pipeline>/csv/            gp, scan, ftest, cov, mean tables
#   <root>/<pipeline>/json/           goodness of fit
#   <root>/<pipeline>/datacard/txt/   Combine text datacards
#   <root>/<pipeline>/datacard/json/  the numbers that went into the card
#   <root>/<pipeline>/datacard/root/  shape-card inputs (only with write_shape_card)
#   <root>/summary/png/               the same plot from every pipeline in one figure (make_pipeline_grid)
# ---------------------------------------------------------------------------------------------------------------
OUT_SUBDIRS = {"png": "png", "csv": "csv", "json": "json", "card_txt": "datacard/txt", "card_json": "datacard/json",
               "root": "datacard/root"}


def out_path(stem, kind, suffix="", sub=None):
    """<folder of stem>/<subfolder for kind>[/<sub>]/<name of stem><suffix>, creating the folder.
    kind is one of png, csv, json, card_txt, card_json, root. sub: an optional folder below it (png/gpr_fit, png/basic_fit)."""
    stem = Path(stem)
    d = stem.parent / OUT_SUBDIRS[kind]
    if sub:
        d = d / sub
    d.mkdir(parents=True, exist_ok=True)
    return str(d / f"{stem.name}{suffix}")


def _natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def make_pipeline_grid(plot_name, root, pipelines=None, ncols=2, panel_width=10.0, dpi=150, ext=".png", out_dir=None, png_sub=None):
    """Tile the plot called `plot_name` from every pipeline folder into one figure (2 columns by default, so six
    pipelines make 3 rows x 2 columns, filled row by row).

    Looks for <root>/<pipeline>/png[/<png_sub>]/<plot_name><ext> and writes <root>/summary/png[/<png_sub>]/<plot_name><ext> (same name).
    pipelines=None uses every sub-folder of root that has the plot, in natural order (ObjDef9, 10, 11, ...); an explicit
    list keeps its order and shows a labelled empty panel for a pipeline whose plot is not there yet.
    Returns the output path, or None when no pipeline has the plot. The file is written under a temporary name and
    renamed, so several post-processing jobs finishing at the same time cannot leave a half-written image."""
    import math
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    root = Path(root)
    name = str(plot_name)
    if name.endswith(ext):
        name = name[: -len(ext)]
    if pipelines is None:
        pipelines = sorted((d.name for d in root.iterdir()
                            if d.is_dir() and d.name != "summary" and (d / "png" / (png_sub or "") / f"{name}{ext}").is_file()),
                           key=_natural_key)
    imgs = {}
    for p in pipelines:
        f = root / p / "png" / (png_sub or "") / f"{name}{ext}"
        try:
            imgs[p] = mpimg.imread(str(f)) if f.is_file() else None
        except OSError:                                   # being written by another job right now
            imgs[p] = None
    have = [im for im in imgs.values() if im is not None]
    if not have:
        return None
    h, w = have[0].shape[:2]
    panel_h = panel_width * h / w
    n = len(pipelines)
    nrow = math.ceil(n / ncols)
    try:                                                  # layout="none": a plot style can switch on a layout engine
        fig, axes = plt.subplots(nrow, ncols, squeeze=False, layout="none",
                                 figsize=(ncols * panel_width, nrow * (panel_h + 0.5)))
    except TypeError:
        fig, axes = plt.subplots(nrow, ncols, squeeze=False, figsize=(ncols * panel_width, nrow * (panel_h + 0.5)))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.97, hspace=0.12, wspace=0.01)
    for i, p in enumerate(pipelines):
        ax = axes[i // ncols][i % ncols]
        ax.axis("off")
        if imgs[p] is None:
            ax.text(0.5, 0.5, f"{p}: not available yet", ha="center", va="center", transform=ax.transAxes, color="0.4")
        else:
            ax.imshow(imgs[p])
        ax.set_title(p.replace("withHLT_", ""), fontsize=16, fontweight="bold", loc="left")
    for j in range(n, nrow * ncols):
        axes[j // ncols][j % ncols].axis("off")
    out_dir = Path(out_dir) if out_dir else root / "summary" / "png" / (png_sub or "")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}{ext}"
    tmp = out_dir / f".{name}.tmp{os.getpid()}{ext}"
    fig.savefig(str(tmp), dpi=dpi)
    plt.close(fig)
    os.replace(tmp, out)
    return str(out)


if __name__ == "__main__":
    # toy validation: smooth falling spectrum (closure must hold, pull ~ N(0,1)) vs a bump inside the window
    rng = np.random.default_rng(3)
    edges = np.arange(50.0, 210.0, 10.0)
    SR, CRS = (100.0, 150.0), [(50.0, 100.0), (150.0, 200.0)]

    def toy(bump, n=30000):
        m = rng.exponential(60.0, 6 * n) + 40.0           # falling spectrum
        keep = rng.uniform(size=m.size) < 1.0 / (1.0 + np.exp(-(m - 70.0) / 10.0))   # turn-on
        m = m[keep][:n]
        if bump:
            b = rng.normal(125.0, 12.0, int(bump * n))
            m = np.concatenate([m, b])
        w = rng.lognormal(0.0, 0.7, m.size)
        h, _ = np.histogram(m, bins=edges, weights=w)
        v, _ = np.histogram(m, bins=edges, weights=w ** 2)
        return h, v

    for label, bump in [("smooth", 0.0), ("bump +10% of events", 0.10)]:
        pulls, rel = [], []
        for _ in range(300):
            h, v = toy(bump)
            r = predict_window(edges, h, v, SR, CRS)
            pulls.append(r["pull"]); rel.append((r["pred"] - r["obs"]) / r["obs"])
        pulls = np.array(pulls)
        print(f"{label:22s} pull mean={pulls.mean():+.2f} std={pulls.std():.2f}  "
              f"median (pred-obs)/obs={np.median(rel):+.1%}")