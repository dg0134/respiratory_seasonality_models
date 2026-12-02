#!/usr/bin/env python3
"""
Exploratory analyses for the companion paper. The primary results stay in companion_models.py.

Run from the project folder, after the main steps have been run once:
    python exploratory_models.py weather   # daily Open-Meteo Jan 2022-Feb 2026, adds absolute humidity
    python exploratory_models.py check     # verifies inputs and that the main results reproduce
    python exploratory_models.py run       # lag, age, site, humidity, seasonality, correlations + figures
    python exploratory_models.py figures   # redraw figures only, from exploratory_results.xlsx
    python exploratory_models.py avplots   # added-variable plots by lag (also run by "run")
    python exploratory_models.py paperfigure  # combined figure, 7-inch double-column width
    python exploratory_models.py windows   # school-term and travel-season windows by site (workbook only)

Analyses (all negative binomial, log-tests offset, Newey-West errors within panel, as in the main models):
  1. Distributed lags 0-2 months for temperature and air arrivals: all ages, children, adults, and by site
  2. Children vs adults: one stacked model per pathogen with age-by-predictor interactions
  3. Site-specific associations with a test of heterogeneity across sites
  4. Absolute humidity in place of relative humidity
  5. Seasonal adjustment: calendar-month effects vs one annual harmonic vs none
  6. Overlap among predictors: correlations, share explained by site and month, VIF

Outputs go to outputs/exploratory/. Do not post cell-level output (workbook cells <11).
"""
import argparse
import sys

import numpy as np
import pandas as pd

import companion_models as m

OUT = m.OUT / "exploratory"
WEATHER_EXT = OUT / "weather_monthly_extended.csv"
LAG_START = "2022-01-01"  # two months before the study window, for lags 1 and 2
LAGS = (0, 1, 2)

BASE = ["temp_f", "humidity_pct", "precip_in", "wind_mph", "log_arrivals", "school"]
EXPOSURES = ["temp_f", "humidity_pct", "abs_hum", "precip_in", "wind_mph", "log_arrivals"]
UNITS = {
    "temp_f": ("Temperature", "per 5 °F", 5.0),
    "humidity_pct": ("Relative humidity", "per 10 points", 10.0),
    "abs_hum": ("Absolute humidity", "per 1 g/m³", 1.0),
    "precip_in": ("Precipitation", "per 1 inch", 1.0),
    "wind_mph": ("Maximum wind", "per 5 mph", 5.0),
    "log_arrivals": ("Air arrivals", "per 10% more", np.log(1.10)),
    "school": ("School in session", "full month vs none", 1.0),
}
COINF = ["RP_share_pct", "Age_le5_share_pct"]
PATHOGENS = m.PATHOGENS
OUTCOMES = PATHOGENS + ["Coinfection"]
Z = 1.959964


def ptxt(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"


# ---- Weather with absolute humidity and two lead-in months --------------------
def abs_humidity(temp_c, rh):
    """Absolute humidity, g/m3, from air temperature (°C) and relative humidity (%)."""
    return 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5)) * rh * 2.1674 / (273.15 + temp_c)


def cmd_weather():
    import requests

    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for site, cfg in m.SITES.items():
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": cfg["lat"], "longitude": cfg["lon"],
                "start_date": LAG_START, "end_date": m.END,
                "daily": "temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean,wind_speed_10m_max",
                "hourly": "temperature_2m,relative_humidity_2m",
                "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
                "precipitation_unit": "inch", "timezone": "auto",
            },
            timeout=180,
        )
        r.raise_for_status()
        j = r.json()
        d = pd.DataFrame(j["daily"])
        d["YM"] = d["time"].str[:7]
        h = pd.DataFrame(j["hourly"])
        h["YM"] = h["time"].str[:7]
        h["ah"] = abs_humidity((h.temperature_2m - 32) / 1.8, h.relative_humidity_2m)
        mo = d.groupby("YM", as_index=False).agg(
            temp_f=("temperature_2m_mean", "mean"),
            humidity_pct=("relative_humidity_2m_mean", "mean"),
            precip_in=("precipitation_sum", "sum"),
            wind_mph=("wind_speed_10m_max", "mean"),
            days_missing=("temperature_2m_mean", lambda s: int(s.isna().sum())),
        )
        mo = mo.merge(h.groupby("YM", as_index=False).ah.mean().rename(columns={"ah": "abs_hum"}), on="YM")
        mo.insert(0, "Site", site)
        frames.append(mo)
    w = pd.concat(frames, ignore_index=True)
    w.to_csv(WEATHER_EXT, index=False)
    print(f"Wrote {WEATHER_EXT} ({len(w)} rows; expected 200)")
    print(w.groupby("Site")[["temp_f", "humidity_pct", "abs_hum"]].mean().round(1))


# ---- Data ---------------------------------------------------------------------
def predictors_with_lags():
    """Site-month predictors Jan 2022-Feb 2026 with lags 1 and 2 of each exposure."""
    if not WEATHER_EXT.exists():
        sys.exit(f"Missing {WEATHER_EXT}. Run: python exploratory_models.py weather")
    w = pd.read_csv(WEATHER_EXT)
    start = m.START
    m.START = LAG_START  # load_arrivals reads this global for its window
    try:
        a = m.load_arrivals()
    finally:
        m.START = start
    x = w.merge(a, on=["Site", "YM"], how="left").sort_values(["Site", "YM"]).reset_index(drop=True)
    months = pd.period_range(LAG_START[:7], m.END[:7], freq="M").astype(str)
    for site, g in x.groupby("Site"):
        if list(g.YM) != list(months):
            sys.exit(f"STOPPED: {site} does not have every month {months[0]}-{months[-1]}.")
    if x[EXPOSURES].isna().any().any() or w.days_missing.sum():
        sys.exit("STOPPED: missing weather or arrivals values.")
    for e in EXPOSURES:
        for k in LAGS[1:]:
            x[f"{e}_l{k}"] = x.groupby("Site")[e].shift(k)
    school = pd.read_csv(m.SCHOOL_CSV)[["Site", "YM", "school"]]
    x = x.merge(school, on=["Site", "YM"], how="inner")  # study months only
    if len(x) != 192 or x.isna().any().any():
        sys.exit("STOPPED: predictors incomplete for the 192 study site-months.")
    return x


def outcome_frames(x):
    """Long frames by outcome and age group, joined to predictors."""
    book = pd.ExcelFile(m.WORKBOOK)
    allx = book.parse("Model_data")
    kids = book.parse("Model_data_children")
    adults = allx.merge(kids[["Site", "YM", "Pathogen", "Tested", "Detected"]], on=["Site", "YM", "Pathogen"], suffixes=("", "_k"))
    adults["Tested"] -= adults.pop("Tested_k")
    adults["Detected"] -= adults.pop("Detected_k")
    if (adults[["Tested", "Detected"]] < 0).any().any():
        sys.exit("STOPPED: children's counts exceed all-age counts.")
    if (adults.Tested == 0).any():
        sys.exit("STOPPED: an adult site-month has zero tests.")
    co = book.parse("Model_coinfection").assign(Pathogen="Coinfection")
    j = lambda d: d.merge(x, on=["Site", "YM"], how="inner", validate="m:1")
    return {"All ages": j(pd.concat([allx, co], ignore_index=True)), "Children ≤18 y": j(kids), "Adults >18 y": j(adults)}


# ---- Fitting ------------------------------------------------------------------
def fit(df, rhs, panel="Site"):
    """NB2 with profile-likelihood dispersion and Newey-West errors within panel (as main models)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy.optimize import minimize_scalar

    df = df.sort_values([panel, "YM"]).reset_index(drop=True)
    formula = "Detected ~ " + " + ".join(rhs)
    offset = np.log(df.Tested)

    def model(alpha):
        fam = sm.families.NegativeBinomial(alpha=alpha, link=sm.families.links.Log())
        return smf.glm(formula, data=df, family=fam, offset=offset)

    opt = minimize_scalar(lambda la: -model(np.exp(la)).fit(maxiter=200).llf,
                          bounds=(np.log(m.ALPHA_FLOOR), np.log(50.0)), method="bounded", options={"xatol": 1e-5})
    alpha = float(np.exp(opt.x))
    alpha = m.ALPHA_FLOOR if alpha < 1e-4 else alpha
    mod = model(alpha)
    if np.linalg.matrix_rank(mod.exog) < mod.exog.shape[1]:
        raise RuntimeError(f"Design is not full rank: {formula}")
    groups = df[panel].astype("category").cat.codes.values
    res = mod.fit(maxiter=500, cov_type="hac-panel", cov_kwds={"groups": groups, "maxlags": m.HAC_LAGS})
    if not res.converged or not np.isfinite(res.bse).all():
        raise RuntimeError(f"Did not converge: {formula}")
    return res, alpha


def combo(res, names, weights, mult):
    """RR, CI and P for a weighted sum of coefficients (e.g. cumulative lag, or a difference)."""
    w = pd.Series(weights, index=names, dtype=float)
    b = float(res.params[names] @ w) * mult
    se = float(np.sqrt(w @ res.cov_params().loc[names, names] @ w)) * mult
    from scipy.stats import norm

    return np.exp(b), np.exp(b - Z * se), np.exp(b + Z * se), 2 * norm.sf(abs(b / se))


def extras(outcome):
    return COINF if outcome == "Coinfection" else []


def subset(frames, group, outcome):
    d = frames[group]
    return d[d.Pathogen == outcome]


def row(**k):
    return k


# ---- 1. Lags --------------------------------------------------------------------
LAG_EXPOSURES = ["temp_f", "log_arrivals"]  # temperature and air travel only


def lag_analysis(frames):
    rows = []
    for group in frames:
        outs = OUTCOMES if group == "All ages" else PATHOGENS
        for outcome in outs:
            d = subset(frames, group, outcome)
            for e in LAG_EXPOSURES:
                terms = [e] + [f"{e}_l{k}" for k in LAGS[1:]]
                rhs = terms + [p for p in BASE if p != e] + extras(outcome) + ["C(Site)", "C(Month)"]
                res, alpha = fit(d, rhs)
                label, unit, mult = UNITS[e]
                for k, t in zip(LAGS, terms):
                    rows.append(row(Group=group, Outcome=outcome, Exposure=label, Unit=unit, Lag=f"Lag {k}",
                                    **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, [t], [1], mult))), N=int(res.nobs)))
                rows.append(row(Group=group, Outcome=outcome, Exposure=label, Unit=unit, Lag="Cumulative 0-2",
                                **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, terms, [1] * len(terms), mult))), N=int(res.nobs)))
            print(f"  lags: {group:15s} {outcome}")
    return pd.DataFrame(rows)


def site_lag_analysis(frames):
    """Lags 0-2 with a separate lag curve for each site (other predictors pooled), all ages."""
    rows = []
    sites = sorted(m.SITES)
    for outcome in OUTCOMES:
        d = subset(frames, "All ages", outcome)
        for e in LAG_EXPOSURES:
            terms = [e] + [f"{e}_l{k}" for k in LAGS[1:]]
            rhs = [f"C(Site):{t}" for t in terms] + [p for p in BASE if p != e] + extras(outcome) + ["C(Site)", "C(Month)"]
            res, alpha = fit(d, rhs)
            names = {s: [f"C(Site)[{s}]:{t}" for t in terms] for s in sites}
            pidx = list(res.params.index)
            R = np.zeros((len(sites) - 1, len(pidx)))
            for i in range(len(sites) - 1):
                for n in names[sites[i]]:
                    R[i, pidx.index(n)] += 1
                for n in names[sites[i + 1]]:
                    R[i, pidx.index(n)] -= 1
            het = float(np.squeeze(res.wald_test(R, scalar=True).pvalue))
            label, unit, mult = UNITS[e]
            for s in sites:
                for k, n in zip(LAGS, names[s]):
                    rows.append(row(Site=s, Outcome=outcome, Exposure=label, Unit=unit, Lag=f"Lag {k}",
                                    **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, [n], [1], mult))),
                                    P_heterogeneity_cumulative=het))
                rows.append(row(Site=s, Outcome=outcome, Exposure=label, Unit=unit, Lag="Cumulative 0-2",
                                **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, names[s], [1] * len(terms), mult))),
                                P_heterogeneity_cumulative=het))
        print(f"  lags by site: {outcome}")
    return pd.DataFrame(rows)


# ---- 2. Children vs adults -------------------------------------------------------
def age_analysis(frames):
    rows = []
    for outcome in PATHOGENS:
        k = subset(frames, "Children ≤18 y", outcome).assign(Age="Children")
        a = subset(frames, "Adults >18 y", outcome).assign(Age="Adults")
        d = pd.concat([k, a], ignore_index=True)
        d["panel"] = d.Site + "_" + d.Age
        d["MonthAdult"] = np.where((d.Age == "Adults") & (d.Month != 1), d.Month, 0)
        rhs = [f"C(Age, Treatment('Children')):{p}" for p in BASE] + ["C(panel)", "C(Month)", "C(MonthAdult)"]
        res, alpha = fit(d, rhs, panel="panel")
        for p in BASE:
            label, unit, mult = UNITS[p]
            nc = f"C(Age, Treatment('Children'))[Children]:{p}"
            na = f"C(Age, Treatment('Children'))[Adults]:{p}"
            for who, nm in (("Children ≤18 y", nc), ("Adults >18 y", na)):
                rows.append(row(Outcome=outcome, Predictor=label, Unit=unit, Comparison=who,
                                **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, [nm], [1], mult)))))
            rows.append(row(Outcome=outcome, Predictor=label, Unit=unit, Comparison="Ratio, adults/children",
                            **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, [na, nc], [1, -1], mult)))))
        print(f"  age: {outcome}")
    return pd.DataFrame(rows)


# ---- 3. Site-specific --------------------------------------------------------------
def site_analysis(frames):
    rows = []
    sites = sorted(m.SITES)
    for outcome in OUTCOMES:
        d = subset(frames, "All ages", outcome)
        for p in BASE:
            rhs = [f"C(Site):{p}"] + [q for q in BASE if q != p] + extras(outcome) + ["C(Site)", "C(Month)"]
            res, alpha = fit(d, rhs)
            names = [f"C(Site)[{s}]:{p}" for s in sites]
            R = np.zeros((len(sites) - 1, len(res.params)))
            idx = [list(res.params.index).index(n) for n in names]
            for i in range(len(sites) - 1):
                R[i, idx[i]], R[i, idx[i + 1]] = 1, -1
            het = float(np.squeeze(res.wald_test(R, scalar=True).pvalue))
            label, unit, mult = UNITS[p]
            for s, n in zip(sites, names):
                rows.append(row(Outcome=outcome, Predictor=label, Unit=unit, Site=s,
                                **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, [n], [1], mult))), P_heterogeneity=het))
        print(f"  sites: {outcome}")
    return pd.DataFrame(rows)


# ---- 4 and 5. Humidity measure and seasonal adjustment -------------------------
def variant_analysis(frames):
    rows = []
    variants = {
        "Main (relative humidity, month effects)": (BASE, ["C(Month)"]),
        "Absolute humidity": ([p if p != "humidity_pct" else "abs_hum" for p in BASE], ["C(Month)"]),
        "Annual harmonic instead of month effects": (BASE, ["sin12", "cos12"]),
        "No seasonal adjustment": (BASE, []),
    }
    for outcome in OUTCOMES:
        d = subset(frames, "All ages", outcome).copy()
        d["sin12"], d["cos12"] = np.sin(2 * np.pi * d.Month / 12), np.cos(2 * np.pi * d.Month / 12)
        for name, (preds, season) in variants.items():
            res, alpha = fit(d, preds + extras(outcome) + ["C(Site)"] + season)
            for p in preds:
                label, unit, mult = UNITS[p]
                rows.append(row(Outcome=outcome, Model=name, Predictor=label, Unit=unit,
                                **dict(zip(["RR", "CI_low", "CI_high", "P"], combo(res, [p], [1], mult))), AIC=res.aic))
        print(f"  variants: {outcome}")
    return pd.DataFrame(rows)


# ---- 6. Overlap among predictors --------------------------------------------------
def overlap_analysis(x):
    import statsmodels.formula.api as smf

    cols = ["temp_f", "humidity_pct", "abs_hum", "precip_in", "wind_mph", "log_arrivals", "school"]
    labels = [UNITS[c][0] for c in cols]
    x = x.assign(Month=x.YM.str[5:].astype(int))
    raw = x[cols].corr()
    resid = pd.DataFrame({c: smf.ols(f"{c} ~ C(Site) + C(Month)", data=x).fit().resid for c in cols})
    within = resid.corr()
    raw.index = raw.columns = within.index = within.columns = labels
    share = []
    for c, lab in zip(cols, labels):
        r_site = smf.ols(f"{c} ~ C(Site)", data=x).fit().rsquared
        r_both = smf.ols(f"{c} ~ C(Site) + C(Month)", data=x).fit().rsquared
        share.append(row(Predictor=lab, Explained_by_site=r_site, Added_by_calendar_month=r_both - r_site,
                         Remaining_for_model=1 - r_both))
    vif = []
    main = ["temp_f", "humidity_pct", "precip_in", "wind_mph", "log_arrivals", "school"]
    for c in main:
        others = [o for o in main if o != c]
        r2 = smf.ols(f"{c} ~ " + " + ".join(others), data=resid).fit().rsquared
        vif.append(row(Predictor=UNITS[c][0], VIF_after_site_and_month=1 / (1 - r2)))
    return raw, within, pd.DataFrame(share), pd.DataFrame(vif)


# ---- Figures ------------------------------------------------------------------
def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42})
    return plt


def _forest(plt, t, rows, cols, row_key, col_key, series_key, series, colors, markers, name, note, row_labels=None):
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.0 * len(cols) + 1.6, 1.25 * len(rows) * max(1, len(series) / 3) + 1.3),
                             sharey="row", squeeze=False)
    n = len(series)
    for c, col in enumerate(cols):
        sub_c = t[t[col_key] == col]
        lo, hi = sub_c.CI_low.min(), sub_c.CI_high.max()
        for r, rw in enumerate(rows):
            ax = axes[r, c]
            ax.axvline(1, color=m.MUTED, lw=0.9, zorder=1)
            for i, s in enumerate(series):
                q = sub_c[(sub_c[row_key] == rw) & (sub_c[series_key] == s)]
                if q.empty:
                    continue
                q = q.iloc[0]
                y = (n - 1) / 2 - i
                ax.plot([q.CI_low, q.CI_high], [y, y], color=colors[i], lw=1.5, solid_capstyle="round", zorder=2)
                ax.plot(q.RR, y, markers[i], ms=6, color=colors[i], mfc=colors[i] if q.P < 0.05 else "white", mew=1.3, zorder=3)
            ax.set_ylim(-(n / 2 + 0.1), n / 2 + 0.1)
            ax.set_yticks([])
            m.style_axes(ax)
            m.log_ticks(ax, lo, hi)
            if r == 0:
                ax.set_title(col.replace(", ", "\n", 1), fontsize=9, color=m.INK, pad=8)
            if c == 0:
                ax.set_ylabel((row_labels or {}).get(rw, rw), rotation=0, ha="right", va="center", fontsize=9, color=m.INK, labelpad=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.2)
    handles = [plt.Line2D([], [], color=colors[i], marker=markers[i], lw=1.5, ms=6, label=s) for i, s in enumerate(series)]
    fig.legend(handles=handles, loc="lower center", ncol=min(5, n), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.035), labelcolor=m.INK)
    fig.text(0.5, 0.085, "Adjusted rate ratio with 95% CI (log scale; separate range for each column)", fontsize=9, color=m.INK, ha="center")
    fig.text(0.5, 0.008, note, fontsize=8, color=m.MUTED, ha="center")
    m.save_fig(fig, name, OUT / "figures")


def _log_y(ax, lo, hi):
    """Plain-number ticks on a log y-axis, always including 1."""
    from matplotlib.ticker import FixedLocator, NullLocator

    lo, hi = min(lo, 1.0), max(hi, 1.0)
    pad = (np.log(hi) - np.log(lo)) * 0.08 + 0.01
    bottom, top = lo * np.exp(-pad), hi * np.exp(pad)
    ax.set_yscale("log")
    ax.set_ylim(bottom, top)
    nice = [0.1, 0.25, 0.5, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0]
    width = np.log(top) - np.log(bottom)
    ticks = [1.0]
    for t in sorted((t for t in nice if bottom <= t <= top and t != 1.0), key=lambda t: -abs(np.log(t))):
        if all(abs(np.log(t) - np.log(u)) >= 0.22 * width for u in ticks):
            ticks.append(t)
    ax.yaxis.set_major_locator(FixedLocator(sorted(ticks)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in sorted(ticks)])


def _lagplot(plt, t, rows, groups, colors, markers, name, note, cols=None, group_field="Group", share="col",
             ref=None, ref_label=None, title_fn=None, ref_col=None):
    """Lag-response grid: lag on x, rate ratio on y; cumulative effect set apart on the right.

    cols: values of t.Col, one per column. share: y-range shared down columns ("col") or along rows ("row").
    ref: optional frame drawn as a dashed gray reference in every panel; ref_col maps a column to ref's Col.
    """
    cols = cols or [f"{UNITS[e][0]}, {UNITS[e][1]}" for e in LAG_EXPOSURES]
    title_fn = title_fn or (lambda c: c.replace(", ", "\n", 1))
    ref_col = ref_col or (lambda c: c)
    lag_x = {"Lag 0": 0, "Lag 1": 1, "Lag 2": 2, "Cumulative 0-2": 3.3}
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols) + 1.4, 1.75 * len(rows) + 1.3), squeeze=False)
    n = len(groups) + (ref is not None)
    shown = t[t.Col.isin(cols) & t.Outcome.isin(rows)]
    clipped = False
    for c, col in enumerate(cols):
        sub_c = shown[shown.Col == col]
        for r, outcome in enumerate(rows):
            span = sub_c if share == "col" else shown[shown.Outcome == outcome]
            lo, hi = span.CI_low.min(), span.CI_high.max()
            if share == "row":  # keep imprecise sites from flattening the others; their CIs clip at the edge
                lo, hi = max(lo, span.RR.min() / 2.5), min(hi, span.RR.max() * 2.5)
                clipped = clipped or (span.CI_low < lo).any() or (span.CI_high > hi).any()
            present = [g for g in groups if ((sub_c.Outcome == outcome) & (sub_c[group_field] == g)).any()]
            ax = axes[r, c]
            if ref is not None:
                rq = ref[(ref.Outcome == outcome) & (ref.Col == ref_col(col))].copy()
                rq["x"] = rq.Lag.map(lag_x)
                rl = rq[rq.Lag != "Cumulative 0-2"].sort_values("x")
                ax.plot(rl.x, rl.RR, color="#9a9994", lw=1.2, ls="--", zorder=1.5)
                rc = rq[rq.Lag == "Cumulative 0-2"]
                ax.plot(rc.x - 0.25, rc.RR, "D", ms=4.5, color="#9a9994", mfc="white", mew=1.0, zorder=1.5)
            ax.axhline(1, color=m.MUTED, lw=0.9, zorder=1)
            ax.axvline(2.65, color=m.GRID, lw=0.8, ls=":", zorder=1)
            for i, g in enumerate(groups):
                q = sub_c[(sub_c.Outcome == outcome) & (sub_c[group_field] == g)].copy()
                if q.empty:
                    continue
                j, k = present.index(g), len(present)
                q["x"] = q.Lag.map(lag_x) + (j - (k - 1) / 2) * 0.16
                lags = q[q.Lag != "Cumulative 0-2"].sort_values("x")
                ax.fill_between(lags.x, lags.CI_low, lags.CI_high, color=colors[i], alpha=0.13, lw=0, zorder=1)
                ax.plot(lags.x, lags.RR, color=colors[i], lw=1.6, zorder=2)
                for _, p in q.iterrows():
                    ax.plot([p.x, p.x], [p.CI_low, p.CI_high], color=colors[i], lw=1.3, solid_capstyle="round", zorder=2)
                    mk = "D" if p.Lag == "Cumulative 0-2" else markers[i]
                    ax.plot(p.x, p.RR, mk, ms=5.5, color=colors[i], mfc=colors[i] if p.P < 0.05 else "white", mew=1.2, zorder=3)
            _log_y(ax, lo, hi)
            ax.set_xlim(-0.45, 3.75)
            ax.set_xticks([0, 1, 2, 3.3], ["0", "1", "2", "0–2"] if r == len(rows) - 1 else [])
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(m.MUTED)
            ax.tick_params(colors=m.MUTED, length=3, labelsize=8)
            if r == 0:
                ax.set_title(title_fn(col), fontsize=9, color=m.INK, pad=8)
            if c == 0:
                ax.set_ylabel(outcome, fontsize=9.5, color=m.INK, labelpad=6)
    fig.tight_layout(rect=(0.0, 0.11 if n > 1 else 0.08, 1, 1), w_pad=1.0, h_pad=1.0)
    fig.text(0.5, 0.075 if n > 1 else 0.05, "Lag (months); 0–2 = cumulative rate ratio. Y-axis: adjusted rate ratio with 95% CI (log scale)",
             fontsize=9, color=m.INK, ha="center")
    if n > 1:
        handles = [plt.Line2D([], [], color=colors[i], marker=markers[i], lw=1.6, ms=6, label=g) for i, g in enumerate(groups)]
        if ref is not None:
            handles.append(plt.Line2D([], [], color="#9a9994", lw=1.2, ls="--", label=ref_label))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.025), labelcolor=m.INK)
    if clipped:
        note += " Intervals beyond the panel edge are truncated."
    import textwrap

    fig.text(0.5, 0.006, textwrap.fill(note, int(fig.get_figwidth() * 15)), fontsize=8, color=m.MUTED, ha="center")
    m.save_fig(fig, name, OUT / "figures")


def figures(lag, age, site, raw, within, site_lag=None):
    plt = _setup()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    lag = lag.assign(Col=lag.Exposure + ", " + lag.Unit)
    note = "Each exposure modeled at lags 0-2 months with other predictors at lag 0. Filled: P < .05; open: P ≥ .05. Shading: 95% CI."
    _lagplot(plt, lag[lag.Group == "All ages"], OUTCOMES, ["All ages"], [m.SERIES[0]], ["o"],
             "figureE1_lag_response_all_ages", "All ages. " + note)
    _lagplot(plt, lag[lag.Group != "All ages"], PATHOGENS, ["Children ≤18 y", "Adults >18 y"], [m.SERIES[0], m.SERIES[1]],
             ["o", "s"], "figureE2_lag_response_by_age", note)
    if site_lag is not None:
        sl = site_lag.assign(Col=site_lag.Site)
        pooled = lag[lag.Group == "All ages"]
        sites = list(m.SITE_COLORS)
        names = {"TAMC": "TAMC (Honolulu)", "MAMC": "MAMC (Seattle-Tacoma)", "BAMC": "BAMC (San Antonio)", "WAMC": "WAMC (Fayetteville)"}
        for i, e in enumerate(LAG_EXPOSURES):
            label, unit, _ = UNITS[e]
            tag = "temperature" if e == "temp_f" else "air_arrivals"
            _lagplot(plt, sl[sl.Exposure == label], OUTCOMES, sites, [m.SITE_COLORS[s] for s in sites], [m.SITE_MARKERS[s] for s in sites],
                     f"figureE{6 + i}_lag_response_by_site_{tag}",
                     f"{label} ({unit}), all ages, separate lag curve for each site. Filled: P < .05; open: P ≥ .05. Dashed gray: all sites pooled.",
                     cols=sites, group_field="Site", share="row", ref=pooled, ref_label="All sites pooled",
                     title_fn=lambda c: names[c], ref_col=lambda c, lab=f"{label}, {unit}": lab)
    age = age.assign(Col=age.Predictor + ", " + age.Unit)
    a = age[age.Comparison != "Ratio, adults/children"]
    pcols = [f"{UNITS[p][0]}, {UNITS[p][1]}" for p in BASE]
    _forest(plt, a, PATHOGENS, pcols, "Outcome", "Col", "Comparison", ["Children ≤18 y", "Adults >18 y"],
            [m.SERIES[0], m.SERIES[1]], ["o", "s"], "figureE3_children_vs_adults",
            "One model per pathogen with age-by-predictor interactions; see table for the test of difference. Filled: P < .05.")
    site = site.assign(Col=site.Predictor + ", " + site.Unit)
    sites = list(m.SITE_COLORS)
    _forest(plt, site, OUTCOMES, pcols, "Outcome", "Col", "Site", sites, [m.SITE_COLORS[s] for s in sites],
            [m.SITE_MARKERS[s] for s in sites], "figureE4_site_specific",
            "Site-specific slopes for one predictor at a time; see table for the heterogeneity test. Filled: P < .05.")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), layout="constrained")
    for ax, mat, title in ((axes[0], raw, "Across all site-months"), (axes[1], within, "After removing site and calendar month")):
        im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(mat)), mat.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(mat)), mat.index if ax is axes[0] else [], fontsize=8)
        for i in range(len(mat)):
            for j in range(len(mat)):
                v = mat.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else m.INK)
        ax.set_title(title, fontsize=10, color=m.INK)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson correlation")
    m.save_fig(fig, "figureE5_predictor_correlations", OUT / "figures")


# ---- Steps ----------------------------------------------------------------------
def cmd_check():
    """Verify inputs and that the main models reproduce results_table.xlsx."""
    results = []
    ok = lambda name, passed, detail="": results.append((name, "PASS" if passed else "FAIL", detail))
    book = pd.ExcelFile(m.WORKBOOK)
    main = book.parse("Model_data")
    kids = book.parse("Model_data_children")
    for p, (det, tst) in m.EXPECTED_TOTALS.items():
        s = main[main.Pathogen == p]
        ok(f"Workbook totals, {p}", (s.Detected.sum(), s.Tested.sum()) == (det, tst), f"{s.Detected.sum():,}/{s.Tested.sum():,}")
    for nm, d in (("Model_data", main), ("Model_data_children", kids)):
        ok(f"{nm}: 48 months x 4 sites x 4 pathogens", len(d) == 768 and not d.duplicated(["Site", "YM", "Pathogen"]).any())
        ok(f"{nm}: no zero tests, detections ≤ tests", (d.Tested > 0).all() and (d.Detected <= d.Tested).all())
    mm = main.merge(kids, on=["Site", "YM", "Pathogen"], suffixes=("", "_k"))
    ok("Children ≤ all ages (tests and detections)", ((mm.Tested_k <= mm.Tested) & (mm.Detected_k <= mm.Detected)).all())
    x = predictors_with_lags()
    ok("Predictors complete for 192 site-months with lags 1-2", True)
    w0 = pd.read_csv(m.WEATHER_CSV)
    w1 = pd.read_csv(WEATHER_EXT).merge(w0, on=["Site", "YM"], suffixes=("", "_main"))
    diff = max((w1[c] - w1[f"{c}_main"]).abs().max() for c in ["temp_f", "humidity_pct", "precip_in", "wind_mph"])
    ok("Extended weather matches main weather (192 months)", len(w1) == 192 and diff < 1e-6, f"max difference {diff:.2g}")
    ok("Absolute humidity in plausible range (2-30 g/m³)", x.abs_hum.between(2, 30).all(), f"{x.abs_hum.min():.1f}-{x.abs_hum.max():.1f}")
    # Reproduce the main table
    ref = pd.read_excel(m.OUT / "results_table.xlsx", sheet_name="Unrounded")
    ref = ref[ref.Analysis == "Main"]
    x0 = m.load_predictors()
    worst = 0.0
    for outcome in OUTCOMES:
        d = (book.parse("Model_coinfection") if outcome == "Coinfection" else main[main.Pathogen == outcome])
        d = d.merge(x0, on=["Site", "YM"], how="left")
        rows, _ = m.run_one(outcome, "Main", d, m.COINF_COVARIATES if outcome == "Coinfection" else None)
        new = pd.DataFrame(rows).merge(ref, on=["Outcome", "Predictor"], suffixes=("", "_ref"))
        worst = max(worst, float((np.log(new.RR) - np.log(new.RR_ref)).abs().max()))
    ok("Main results reproduce results_table.xlsx", worst < 1e-4, f"largest log-RR difference {worst:.2g}")
    OUT.mkdir(parents=True, exist_ok=True)
    rep = pd.DataFrame(results, columns=["Check", "Result", "Detail"])
    rep.to_csv(OUT / "check_report.csv", index=False)
    print(rep.to_string(index=False))
    if (rep.Result == "FAIL").any():
        sys.exit("\nSome checks FAILED. Do not use exploratory results until fixed.")
    print("\nAll checks passed.")


METHODS = (
    "Exploratory analyses used the same negative binomial models, offsets, fixed effects, and Newey-West standard errors as "
    "the primary analysis. First, to assess delayed associations, temperature and log domestic air arrivals were each modeled at "
    "lags of 0, 1, and 2 months, with the other predictors at lag 0; cumulative rate ratios were the sum of the three lag "
    "coefficients. "
    "Weather for January and February 2022 was retrieved so that every study month had lagged values. Lag models were fitted "
    "for all ages, children aged 18 years or younger, and adults older than 18 years (all-age minus child counts), and for all "
    "ages with a separate lag curve for each site, with a Wald test of equal cumulative rate ratios across sites. Second, "
    "children and adults were compared in one model per pathogen with age-specific site, calendar-month, and predictor terms, "
    "and differences were tested with the ratio of adult to child rate ratios. Third, site-specific associations were "
    "estimated for one predictor at a time with a Wald test of equality across sites. Fourth, monthly mean absolute humidity "
    "(g/m³), calculated from hourly temperature and relative humidity, replaced relative humidity. Fifth, calendar-month "
    "effects were replaced by one annual sine-cosine pair or removed. Overlap among predictors was described by Pearson "
    "correlations before and after removing site and calendar-month effects, the share of each predictor's variance explained "
    "by site and calendar month, and variance inflation factors. These analyses were not adjusted for multiple comparisons "
    "and are interpreted as exploratory."
)


def cmd_run():
    x = predictors_with_lags()
    frames = outcome_frames(x)
    print("Fitting models (several minutes)...")
    lag = lag_analysis(frames)
    site_lag = site_lag_analysis(frames)
    age = age_analysis(frames)
    site = site_analysis(frames)
    var = variant_analysis(frames)
    raw, within, share, vif = overlap_analysis(x)
    for t in (lag, site_lag, age, site, var):
        t["RR (95% CI)"] = t.apply(lambda r: f"{r.RR:.2f} ({r.CI_low:.2f}–{r.CI_high:.2f})", axis=1)
        t["P value"] = t.P.map(ptxt)
    site["P heterogeneity"] = site.P_heterogeneity.map(ptxt)
    site_lag["P heterogeneity (cumulative)"] = site_lag.P_heterogeneity_cumulative.map(ptxt)
    with pd.ExcelWriter(OUT / "exploratory_results.xlsx") as w:
        lag.to_excel(w, sheet_name="1_Lags", index=False)
        site_lag.to_excel(w, sheet_name="1b_Lags_by_site", index=False)
        age.to_excel(w, sheet_name="2_Children_vs_adults", index=False)
        site.to_excel(w, sheet_name="3_Site_specific", index=False)
        var.to_excel(w, sheet_name="4-5_Humidity_seasonality", index=False)
        raw.round(3).to_excel(w, sheet_name="6_Correlation_raw")
        within.round(3).to_excel(w, sheet_name="6_Correlation_within")
        share.round(4).to_excel(w, sheet_name="6_Variance_share", index=False)
        vif.round(2).to_excel(w, sheet_name="6_VIF", index=False)
    (OUT / "methods_exploratory.txt").write_text(METHODS + "\n", encoding="utf-8")
    figures(lag, age, site, raw, within, site_lag)
    cmd_avplots()
    print(f"\nWrote exploratory_results.xlsx, methods_exploratory.txt and figures to {OUT}")


# ---- Added-variable plots by lag (linear models of total detections) ------------
AV_EXPOSURES = {"temp_f": ("Temperature", "per +1 °F", 1.0, "Temperature (residual °F)"),
                "log_arrivals": ("Air arrivals", "per 10% more", np.log(1.10), "Air arrivals (residual log passengers)")}
AV_COLORS = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}


def av_data(x):
    """All-age detections summed across the four pathogens, with lagged predictors."""
    keys = ["Site", "YM", "Month"]
    d = pd.ExcelFile(m.WORKBOOK).parse("Model_data").groupby(keys, as_index=False)[["Detected", "Tested"]].sum()
    d = d.merge(x, on=["Site", "YM"], validate="1:1").sort_values(["Site", "YM"]).reset_index(drop=True)
    d["log_tests"] = np.log(d.Tested)
    return d


def av_fit(d, e, by_site):
    """OLS with lags 0-2 of one exposure; returns fit, formula, data. Site models drop the site effect."""
    import statsmodels.formula.api as smf

    terms = [e] + [f"{e}_l{k}" for k in LAGS[1:]]
    fe = ["C(Month)"] if by_site else ["C(Site)", "C(Month)"]
    rhs = terms + [p for p in BASE if p != e] + ["log_tests"] + fe
    formula = "Detected ~ " + " + ".join(rhs)
    if by_site:
        res = smf.ols(formula, data=d).fit(cov_type="HAC", cov_kwds={"maxlags": m.HAC_LAGS})
    else:
        groups = d.Site.astype("category").cat.codes.values
        res = smf.ols(formula, data=d).fit(cov_type="hac-panel", cov_kwds={"groups": groups, "maxlags": m.HAC_LAGS})
    return res, rhs, terms


def av_resid(d, rhs, target):
    import statsmodels.formula.api as smf

    others = " + ".join(t for t in rhs if t != target)
    return smf.ols(f"{target} ~ {others}", data=d).fit().resid, smf.ols(f"Detected ~ {others}", data=d).fit().resid


def cmd_avplots():
    """Added-variable plots with one line per lag (0, 1, 2), pooled and by site."""
    plt = _setup()
    import textwrap

    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    d = av_data(predictors_with_lags())
    sites = list(m.SITE_COLORS)
    groups = [("All sites", d, False)] + [(s, d[d.Site == s].reset_index(drop=True), True) for s in sites]
    rows, fits = [], {}
    for g, dd, by_site in groups:
        for e, (label, unit, mult, _) in AV_EXPOSURES.items():
            res, rhs, terms = av_fit(dd, e, by_site)
            fits[(g, e)] = (res, rhs, terms, dd)
            for k, t in zip(LAGS, terms):
                b, se = res.params[t] * mult, res.bse[t] * mult
                rows.append(row(Group=g, Exposure=label, Unit=unit, Lag=f"Lag {k}", Change_in_monthly_detections=b,
                                CI_low=b - Z * se, CI_high=b + Z * se, P=res.pvalues[t], N=int(res.nobs), Adj_R2=res.rsquared_adj))
    pd.DataFrame(rows).to_excel(OUT / "partial_lag_results.xlsx", index=False)

    def panel(ax, g, e):
        res, rhs, terms, dd = fits[(g, e)]
        label, unit, mult, xlabel = AV_EXPOSURES[e]
        for k, t in zip(LAGS, terms):
            xr, yr = av_resid(dd, rhs, t)
            c = AV_COLORS[k]
            ax.scatter(xr, yr, s=10, color=c, alpha=0.28, linewidths=0, zorder=2)
            span = np.array([xr.min(), xr.max()])
            p = res.pvalues[t]
            ax.plot(span, res.params[t] * span, color=c, lw=2.2, zorder=3, solid_capstyle="round",
                    label=f"Lag {k}: {res.params[t] * mult:+.1f} ({'P<.001' if p < 0.001 else f'P={p:.3f}'})")
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + 0.28 * (top - bottom))
        ax.axhline(0, color=m.GRID, lw=0.8, zorder=1)
        ax.axvline(0, color=m.GRID, lw=0.8, zorder=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(m.MUTED)
        ax.tick_params(colors=m.MUTED, labelsize=8)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right", labelcolor=m.INK, handlelength=1.4)

    base_note = ("Added-variable plots: detections across four pathogens, adjusted for "
                 "{fe}log tests, the other two lags, and all other predictors. "
                 "Legend: change in monthly detections {units}.")
    # Pooled
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, e in zip(axes, AV_EXPOSURES):
        panel(ax, "All sites", e)
        label, unit, _, xlabel = AV_EXPOSURES[e]
        ax.set_title(f"{label} ({unit})", fontsize=10, color=m.INK)
        ax.set_xlabel(xlabel, fontsize=9, color=m.INK)
    axes[0].set_ylabel("Detections (residual)", fontsize=9, color=m.INK)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    note = base_note.format(fe="site, calendar month, ", units="per +1 °F or per 10% more arrivals")
    fig.text(0.5, 0.01, textwrap.fill(note, 150), fontsize=8, color=m.MUTED, ha="center")
    m.save_fig(fig, "figureE8_partial_regression_lags", OUT / "figures")
    # By site
    names = {"TAMC": "TAMC (Honolulu)", "MAMC": "MAMC (Seattle-Tacoma)", "BAMC": "BAMC (San Antonio)", "WAMC": "WAMC (Fayetteville)"}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.4))
    for r, e in enumerate(AV_EXPOSURES):
        label, unit, _, xlabel = AV_EXPOSURES[e]
        for c, s in enumerate(sites):
            ax = axes[r, c]
            panel(ax, s, e)
            ax.set_xlabel(xlabel, fontsize=8.5, color=m.INK)
            if r == 0:
                ax.set_title(names[s], fontsize=10, color=m.INK)
            if c == 0:
                ax.set_ylabel(f"{label} ({unit})\nDetections (residual)", fontsize=9, color=m.INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    note = base_note.format(fe="calendar month, ", units="per +1 °F or per 10% more arrivals") + \
        " Separate model for each site (48 months), so estimates are less precise than pooled ones."
    fig.text(0.5, 0.008, textwrap.fill(note, 190), fontsize=8, color=m.MUTED, ha="center")
    m.save_fig(fig, "figureE9_partial_regression_lags_by_site", OUT / "figures")
    print(f"Wrote partial_lag_results.xlsx and figures E8-E9 to {OUT}")


# ---- Event windows: school terms and travel seasons, by site ----------------------
WINDOWS = {  # name -> anchor calendar month (month 0); reference is the month before
    "School start (Aug)": 8,
    "School return (Jan)": 1,
    "Holiday travel (Dec)": 12,
    "Summer travel (Jun)": 6,
}
REL = [-1, 0, 1, 2]


def window_frames():
    """Monthly counts by site, pathogen and age group, straight from the workbook."""
    book = pd.ExcelFile(m.WORKBOOK)
    allx = book.parse("Model_data")
    kids = book.parse("Model_data_children")
    k = ["Site", "YM", "Pathogen"]
    adults = allx.merge(kids[k + ["Tested", "Detected"]], on=k, suffixes=("", "_k"))
    adults["Tested"] -= adults.pop("Tested_k")
    adults["Detected"] -= adults.pop("Detected_k")
    co = book.parse("Model_coinfection").assign(Pathogen="Coinfection")
    return {"All ages": pd.concat([allx, co], ignore_index=True), "Children ≤18 y": kids, "Adults >18 y": adults}


def window_rows(d, anchor):
    """Rows for months -1..2 around every anchor month in the data; event = the anchor month."""
    have = set(d.YM)
    out = []
    for ym in sorted(have):
        p = pd.Period(ym, freq="M")
        if p.month != anchor or str(p - 1) not in have:
            continue
        for r in REL:
            q = str(p + r)
            if q in have:
                out.append(d[d.YM == q].assign(event=str(p), rel=r))
    return pd.concat(out, ignore_index=True)


def fit_window(df, rhs):
    """NB2 (profile-likelihood dispersion) with heteroskedasticity-robust (HC1) errors."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy.optimize import minimize_scalar

    formula = "Detected ~ " + " + ".join(rhs)
    offset = np.log(df.Tested)

    def model(alpha):
        fam = sm.families.NegativeBinomial(alpha=alpha, link=sm.families.links.Log())
        return smf.glm(formula, data=df, family=fam, offset=offset)

    opt = minimize_scalar(lambda la: -model(np.exp(la)).fit(maxiter=200).llf,
                          bounds=(np.log(m.ALPHA_FLOOR), np.log(50.0)), method="bounded", options={"xatol": 1e-5})
    alpha = float(np.exp(opt.x))
    alpha = m.ALPHA_FLOOR if alpha < 1e-4 else alpha
    mod = model(alpha)
    if np.linalg.matrix_rank(mod.exog) < mod.exog.shape[1]:
        raise RuntimeError("Design is not full rank")
    res = mod.fit(maxiter=500, cov_type="HC1")
    if not res.converged or not np.isfinite(res.bse).all():
        raise RuntimeError("Did not converge")
    return res


def window_analysis():
    from scipy.stats import norm

    frames = window_frames()
    rows, rows_pos = [], []
    for group, data in frames.items():
        outs = OUTCOMES if group == "All ages" else PATHOGENS
        for wname, anchor in WINDOWS.items():
            for outcome in outs:
                d = window_rows(data[data.Pathogen == outcome], anchor)
                cov = extras(outcome)
                for site in ["All sites"] + sorted(m.SITES):
                    dd = d if site == "All sites" else d[d.Site == site]
                    fe = ["C(Site):C(event)"] if site == "All sites" else ["C(event)"]
                    rhs = ["C(rel, Treatment(-1))"] + fe + cov
                    base = dict(Group=group, Window=wname, Outcome=outcome, Site=site,
                                Years=dd.event.nunique(), N_site_months=len(dd))
                    try:
                        res = fit_window(dd, rhs)
                    except Exception as err:  # too sparse to fit: record and move on
                        for r in REL[1:]:
                            rows.append(row(**base, Month=r, RR=np.nan, CI_low=np.nan, CI_high=np.nan, P=np.nan, Note=str(err)))
                        continue
                    for r in REL[1:]:
                        n = f"C(rel, Treatment(-1))[T.{r}]"
                        b, se = res.params[n], res.bse[n]
                        rows.append(row(**base, Month=r, RR=np.exp(b), CI_low=np.exp(b - Z * se),
                                        CI_high=np.exp(b + Z * se), P=2 * norm.sf(abs(b / se)), Note=""))
                    # Positivity by window month, for description
                    pos = dd.groupby("rel")[["Detected", "Tested"]].sum()
                    for r in REL:
                        if r in pos.index:
                            rows_pos.append(row(Group=group, Window=wname, Outcome=outcome, Site=site, Month=r,
                                                Detected=int(pos.loc[r, "Detected"]), Tested=int(pos.loc[r, "Tested"]),
                                                Positivity_pct=100 * pos.loc[r, "Detected"] / pos.loc[r, "Tested"]))
            print(f"  windows: {group:15s} {wname}")
    return pd.DataFrame(rows), pd.DataFrame(rows_pos)


def month_name(anchor, r):
    return pd.Period(f"2024-{anchor:02d}", freq="M").__add__(r).strftime("%b")


def window_figure(t):
    plt = _setup()
    import textwrap

    t = t[(t.Group == "All ages")]
    sites = list(m.SITE_COLORS)
    series = sites + ["All sites"]
    colors = [m.SITE_COLORS[s] for s in sites] + [m.INK]
    markers = [m.SITE_MARKERS[s] for s in sites] + ["D"]
    wins = list(WINDOWS)
    fig, axes = plt.subplots(len(OUTCOMES), len(wins), figsize=(2.9 * len(wins) + 1.3, 1.8 * len(OUTCOMES) + 1.3), squeeze=False)
    clipped = False
    for r, outcome in enumerate(OUTCOMES):
        rowdat = t[(t.Outcome == outcome)].dropna(subset=["RR"])
        lo, hi = rowdat.CI_low.min(), rowdat.CI_high.max()
        lo, hi = max(lo, rowdat.RR.min() / 2.5), min(hi, rowdat.RR.max() * 2.5)
        clipped = clipped or (rowdat.CI_low < lo).any() or (rowdat.CI_high > hi).any()
        for c, w in enumerate(wins):
            ax = axes[r, c]
            ax.axhline(1, color=m.MUTED, lw=0.9, zorder=1)
            for i, sname in enumerate(series):
                q = rowdat[(rowdat.Window == w) & (rowdat.Site == sname)].sort_values("Month")
                if q.empty:
                    continue
                x = np.r_[-1, q.Month.values] + (i - (len(series) - 1) / 2) * 0.09
                y = np.r_[1.0, q.RR.values]
                ls = "--" if sname == "All sites" else "-"
                ax.plot(x, y, color=colors[i], lw=1.8 if sname == "All sites" else 1.3, ls=ls, zorder=2)
                for xi, (_, p) in zip(x[1:], q.iterrows()):
                    ax.plot([xi, xi], [p.CI_low, p.CI_high], color=colors[i], lw=1.0, alpha=0.8, zorder=2)
                    ax.plot(xi, p.RR, markers[i], ms=4.5, color=colors[i], mfc=colors[i] if p.P < 0.05 else "white", mew=1.0, zorder=3)
            _log_y(ax, lo, hi)
            anchor = WINDOWS[w]
            ax.set_xticks(REL, [f"{month_name(anchor, k)}\n(ref)" if k == -1 else month_name(anchor, k) for k in REL]
                          if r == len(OUTCOMES) - 1 else [])
            ax.set_xlim(-1.4, 2.4)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(m.MUTED)
            ax.tick_params(colors=m.MUTED, length=3, labelsize=8)
            if r == 0:
                ax.set_title(w, fontsize=9.5, color=m.INK, pad=8)
            if c == 0:
                ax.set_ylabel(outcome, fontsize=9.5, color=m.INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.0, h_pad=1.0)
    fig.text(0.5, 0.072, "Rate ratio (95% CI, log scale) for each month vs the month before the window; years pooled",
             fontsize=9, color=m.INK, ha="center")
    handles = [plt.Line2D([], [], color=colors[i], marker=markers[i], lw=1.4, ms=5, ls="--" if s == "All sites" else "-",
                          label=s) for i, s in enumerate(series)]
    fig.legend(handles=handles, loc="lower center", ncol=len(series), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.025), labelcolor=m.INK)
    note = ("All ages. Negative binomial models with log tests as offset and year (event) fixed effects, by site and pooled "
            "(site-by-year effects). Filled: P < .05; open: P ≥ .05. Comparisons include the usual seasonal change.")
    if clipped:
        note += " Intervals beyond the panel edge are truncated."
    fig.text(0.5, 0.004, textwrap.fill(note, int(fig.get_figwidth() * 15)), fontsize=8, color=m.MUTED, ha="center")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    m.save_fig(fig, "figureE10_event_windows_by_site", OUT / "figures")


def cmd_windows():
    OUT.mkdir(parents=True, exist_ok=True)
    t, pos = window_analysis()
    t["RR (95% CI)"] = t.apply(lambda r: "" if pd.isna(r.RR) else f"{r.RR:.2f} ({r.CI_low:.2f}–{r.CI_high:.2f})", axis=1)
    t["P value"] = t.P.map(lambda p: "" if pd.isna(p) else ptxt(p))
    t["Month name"] = [month_name(WINDOWS[w], k) for w, k in zip(t.Window, t.Month)]
    with pd.ExcelWriter(OUT / "event_window_results.xlsx") as w:
        t.to_excel(w, sheet_name="Rate_ratios", index=False)
        pos.to_excel(w, sheet_name="Positivity_by_month", index=False)
    window_figure(t)
    failed = t[t.Note != ""][["Group", "Window", "Outcome", "Site"]].drop_duplicates()
    if len(failed):
        print(f"  Note: {len(failed)} small models could not be fitted; see the Note column.")
    print(f"Wrote event_window_results.xlsx and figureE10 to {OUT}")


# ---- Combined figure (double column) -------------------------------------------
FIG_W, FIG_H = 7.0, 7.4  # inches


def cmd_paperfigure():
    """One figure: (A) main rate ratios, (B) lag-response curves, (C) added-variable plots by lag."""
    plt = _setup()
    from matplotlib.ticker import FixedLocator, NullLocator

    plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.labelsize": 6, "ytick.labelsize": 6})
    main_path, expl_path = m.OUT / "results_table.xlsx", OUT / "exploratory_results.xlsx"
    for p, how in ((main_path, "companion_models.py models"), (expl_path, "exploratory_models.py run")):
        if not p.exists():
            sys.exit(f"Missing {p}. Run: python {how}")
    main = pd.read_excel(main_path, sheet_name="Unrounded")
    main = main[(main.Analysis == "Main") & main.Predictor.isin(m.PREDICTOR_ORDER)]
    lag = pd.read_excel(expl_path, sheet_name="1_Lags")
    lag = lag[lag.Group == "All ages"]
    d = av_data(predictors_with_lags())

    fig = plt.figure(figsize=(FIG_W, FIG_H), layout="constrained")
    sA, sB, sC = fig.subfigures(3, 1, height_ratios=[3.35, 2.25, 2.1], hspace=0.02)
    ink, muted = m.INK, m.MUTED

    def clean(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted, labelsize=6)

    # A. Main negative binomial rate ratios
    axA = sA.subplots(5, 6, sharey="row")
    short = {"Temperature, per 5 °F": "Temperature\n(per 5 °F)", "Relative humidity, per 10 points": "Humidity\n(per 10 points)",
             "Precipitation, per 1 inch": "Precipitation\n(per 1 inch)", "Maximum wind, per 5 mph": "Maximum wind\n(per 5 mph)",
             "Domestic air arrivals, per 10% more": "Air arrivals\n(per 10% more)",
             "School in session, full month vs none": "School in session\n(full vs none)"}
    for c, pred in enumerate(m.PREDICTOR_ORDER):
        sub = main[main.Predictor == pred]
        lo, hi = sub.CI_low.min(), sub.CI_high.max()
        for r, outcome in enumerate(m.OUTCOME_ORDER):
            ax = axA[r, c]
            q = sub[sub.Outcome == outcome].iloc[0]
            ax.axvline(1, color=muted, lw=0.6, zorder=1)
            ax.plot([q.CI_low, q.CI_high], [0, 0], color=ink, lw=1.0, solid_capstyle="round", zorder=2)
            ax.plot(q.RR, 0, "o", ms=3.6, color=ink, mfc=ink if q.P < 0.05 else "white", mew=0.8, zorder=3)
            ax.set_yticks([])
            ax.set_ylim(-1, 1)
            m.log_ticks(ax, lo, hi)
            clean(ax)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="x", labelsize=5.5, pad=1.5)
            if r == 0:
                ax.set_title(short[pred], fontsize=6.5, color=ink, pad=3)
            if c == 0:
                ax.set_ylabel(outcome, rotation=0, ha="right", va="center", fontsize=6.5, color=ink, labelpad=4)
    sA.supxlabel("Adjusted rate ratio (95% CI), log scale", fontsize=6.5, color=ink)
    sA.text(0.0, 1.0, "A", fontsize=10, fontweight="bold", va="top", ha="left")

    # B. Lag-response, temperature and air arrivals
    axB = sB.subplots(2, 5)
    lag_x = {"Lag 0": 0, "Lag 1": 1, "Lag 2": 2, "Cumulative 0-2": 3.3}
    color = m.SERIES[0]
    for r, e in enumerate(LAG_EXPOSURES):
        label, unit, _ = UNITS[e]
        rowdat = lag[lag.Exposure == label]
        lo, hi = rowdat.CI_low.min(), rowdat.CI_high.max()
        for c, outcome in enumerate(OUTCOMES):
            ax = axB[r, c]
            q = rowdat[rowdat.Outcome == outcome].copy()
            q["x"] = q.Lag.map(lag_x)
            lg = q[q.Lag != "Cumulative 0-2"].sort_values("x")
            ax.axhline(1, color=muted, lw=0.6, zorder=1)
            ax.axvline(2.65, color=m.GRID, lw=0.6, ls=":", zorder=1)
            ax.fill_between(lg.x, lg.CI_low, lg.CI_high, color=color, alpha=0.14, lw=0, zorder=1)
            ax.plot(lg.x, lg.RR, color=color, lw=1.1, zorder=2)
            for _, p in q.iterrows():
                cc = ink if p.Lag == "Cumulative 0-2" else color
                ax.plot([p.x, p.x], [p.CI_low, p.CI_high], color=cc, lw=0.9, zorder=2)
                ax.plot(p.x, p.RR, "D" if p.Lag == "Cumulative 0-2" else "o", ms=3.4, color=cc,
                        mfc=cc if p.P < 0.05 else "white", mew=0.8, zorder=3)
            _log_y(ax, lo, hi)
            ax.set_xlim(-0.45, 3.75)
            ax.set_xticks([0, 1, 2, 3.3], ["0", "1", "2", "0–2"] if r == 1 else [])
            clean(ax)
            if r == 0:
                ax.set_title(outcome, fontsize=6.5, color=ink, pad=3)
            if c == 0:
                ax.set_ylabel(f"{label}\n({unit})", fontsize=6.5, color=ink)
    sB.supxlabel("Lag (months); 0–2 = cumulative. Y-axis: adjusted rate ratio (95% CI), log scale", fontsize=6.5, color=ink)
    sB.text(0.0, 1.0, "B", fontsize=10, fontweight="bold", va="top", ha="left")

    # C. Added-variable plots by lag, all sites pooled
    axC = sC.subplots(1, 2)
    for ax, e in zip(axC, AV_EXPOSURES):
        label, unit, mult, xlabel = AV_EXPOSURES[e]
        res, rhs, terms = av_fit(d, e, by_site=False)
        for k, t in zip(LAGS, terms):
            xr, yr = av_resid(d, rhs, t)
            c = AV_COLORS[k]
            ax.scatter(xr, yr, s=4, color=c, alpha=0.3, linewidths=0, zorder=2)
            span = np.array([xr.min(), xr.max()])
            p = res.pvalues[t]
            ax.plot(span, res.params[t] * span, color=c, lw=1.4, zorder=3, solid_capstyle="round",
                    label=f"Lag {k}: {res.params[t] * mult:+.1f} ({'P<.001' if p < 0.001 else f'P={p:.2f}'})")
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + 0.32 * (top - bottom))
        ax.axhline(0, color=m.GRID, lw=0.6, zorder=1)
        ax.axvline(0, color=m.GRID, lw=0.6, zorder=1)
        clean(ax)
        ax.set_title(f"{label} ({unit})", fontsize=6.5, color=ink, pad=3)
        ax.set_xlabel(xlabel, fontsize=6.5, color=ink)
        ax.legend(frameon=False, fontsize=5.5, loc="upper right", labelcolor=ink, handlelength=1.2, borderaxespad=0.2)
    axC[0].set_ylabel("Detections (residual)", fontsize=6.5, color=ink)
    sC.text(0.0, 1.0, "C", fontsize=10, fontweight="bold", va="top", ha="left")

    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "Figure1_combined.pdf", facecolor="white")
    fig.savefig(out / "Figure1_combined.png", dpi=600, facecolor="white")
    fig.savefig(out / "Figure1_combined.tif", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    (OUT / "Figure1_caption.txt").write_text(CAPTION + "\n", encoding="utf-8")
    print(f"Wrote Figure1_combined (.pdf, .png, .tif at 600 dpi) and Figure1_caption.txt to {OUT}")


CAPTION = (
    "Figure 1. Associations of weather, air travel, and school terms with monthly respiratory pathogen detections at four "
    "military treatment facilities, March 2022 to February 2026. (A) Adjusted rate ratios with 95% confidence intervals from "
    "negative binomial models with log tests as the offset and site and calendar-month fixed effects; filled markers, P < 0.05. "
    "(B) Lag-response curves for temperature and domestic air arrivals at lags of 0 to 2 months, with the cumulative 0-2 month "
    "rate ratio at right (diamonds); shading and bars, 95% confidence intervals; filled markers, P < 0.05. (C) Added-variable "
    "plots from linear models of detections summed across SARS-CoV-2, influenza A, RSV, and RV/EV, adjusted for site, calendar "
    "month, log tests, the other lags, and all other predictors; each line shows one lag, and the legend gives the change in "
    "monthly detections per 1 °F or per 10% more arrivals. Panels B and C are exploratory. Standard errors in all panels were "
    "Newey-West estimates with three monthly lags within site."
)


def cmd_figures():
    """Redraw all figures from exploratory_results.xlsx without refitting."""
    path = OUT / "exploratory_results.xlsx"
    if not path.exists():
        sys.exit("Missing exploratory_results.xlsx. Run: python exploratory_models.py run")
    x = pd.ExcelFile(path)
    figures(x.parse("1_Lags"), x.parse("2_Children_vs_adults"), x.parse("3_Site_specific"),
            x.parse("6_Correlation_raw", index_col=0), x.parse("6_Correlation_within", index_col=0),
            x.parse("1b_Lags_by_site") if "1b_Lags_by_site" in x.sheet_names else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["weather", "check", "run", "figures", "avplots", "paperfigure", "windows"])
    {"weather": cmd_weather, "check": cmd_check, "run": cmd_run, "figures": cmd_figures, "avplots": cmd_avplots, "paperfigure": cmd_paperfigure, "windows": cmd_windows}[ap.parse_args().step]()
