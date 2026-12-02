#!/usr/bin/env python3
"""
Companion paper: weather, air travel and school terms vs respiratory detections.

Run from the project folder, in this order:
    python companion_models.py weather     # downloads Open-Meteo weather
    python companion_models.py calendar    # builds School_calendar: historical dates, else extrapolated
    python companion_models.py models      # runs all models, writes outputs/
    python companion_models.py figures     # draws outputs/figures/ from those results
    python companion_models.py partial     # OLS added-variable plots, separate from the main table

Expected layout:
    data/Companion_Model_Input_Monthly_Counts.xlsx
    data/t100_segment_monthly.csv   BTS T-100 Domestic Segment arrivals (DEST, YM, Arr_pax)
    data/t100/*.xls                 optional: T-100 Market, only to fill Jan-Feb 2022 for lag models
    calendar_templates.csv
    calendar_documented.csv

The input workbook is not distributed: it contains aggregate cells with fewer than 11 counts.
Do not post cell-level output.
"""
import argparse
import glob
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "data" / "Companion_Model_Input_Monthly_Counts.xlsx"
T100_DIR = ROOT / "data" / "t100"
CAL_TEMPLATES = ROOT / "calendar_templates.csv"
CAL_DOCUMENTED = ROOT / "calendar_documented.csv"
T100_SEGMENT = ROOT / "data" / "t100_segment_monthly.csv"
OUT = ROOT / "outputs"
WEATHER_CSV = OUT / "weather_monthly.csv"
SCHOOL_CSV = OUT / "school_calendar_filled.csv"

# ---- Settings ----------------------------------------------------------------
# Hospital coordinates (Google Maps) and the airport used for arrivals.
SITES = {
    "TAMC": {"lat": 21.360130053604113, "lon": -157.88952075958008, "airport": "HNL"},
    "MAMC": {"lat": 47.10969653293187, "lon": -122.5520914576704, "airport": "SEA"},
    "BAMC": {"lat": 29.460112242621904, "lon": -98.41648017853926, "airport": "SAT"},
    "WAMC": {"lat": 35.14568727123272, "lon": -79.0016565753436, "airport": "FAY"},
}
# Districts used per site. A site with several districts gets the unweighted
# mean of their in-session shares.
SITE_DISTRICTS = {
    "TAMC": ["Hawaii DOE"],
    "MAMC": ["Clover Park SD"],
    "BAMC": ["Fort Sam Houston ISD"],
    "WAMC": ["DoDEA Fort Bragg", "Cumberland County Schools"],
}
ARRIVAL_MEASURE = "Passengers"  # title of the BTS Market files used to fill Jan-Feb 2022
AIRPORT_TITLES = {
    "TAMC": "Honolulu, HI: Daniel K Inouye International",
    "MAMC": "Seattle, WA: Seattle/Tacoma International",
    "BAMC": "San Antonio, TX: San Antonio International",
    "WAMC": "Fayetteville, NC: Fayetteville Regional",
}
HAC_LAGS = 3
START, END = "2022-03-01", "2026-02-28"

# name -> (label, multiplier on the raw coefficient)
PREDICTORS = {
    "temp_f": ("Temperature, per 5 °F", 5.0),
    "humidity_pct": ("Relative humidity, per 10 points", 10.0),
    "precip_in": ("Precipitation, per 1 inch", 1.0),
    "wind_mph": ("Maximum wind, per 5 mph", 5.0),
    "log_arrivals": ("Domestic air arrivals, per 10% more", np.log(1.10)),
    "school": ("School in session, full month vs none", 1.0),
}
COINF_COVARIATES = {
    "RP_share_pct": ("Syndromic panel share, per 10 points", 10.0),
    "Age_le5_share_pct": ("Age ≤5 share, per 10 points", 10.0),
}
PATHOGENS = ["SARS-CoV-2", "Influenza A", "RSV", "RV/EV"]
# Detected and tested totals in the input workbook, checked before any model is fitted.
EXPECTED_TOTALS = {
    "Influenza A": (14522, 193830),
    "RSV": (5555, 117546),
    "RV/EV": (7129, 31189),
    "SARS-CoV-2": (41117, 309705),
}


# ---- Weather -----------------------------------------------------------------
def cmd_weather():
    import requests

    OUT.mkdir(exist_ok=True)
    frames = []
    for site, cfg in SITES.items():
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": cfg["lat"],
                "longitude": cfg["lon"],
                "start_date": START,
                "end_date": END,
                "daily": "temperature_2m_mean,precipitation_sum,"
                "relative_humidity_2m_mean,wind_speed_10m_max",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "precipitation_unit": "inch",
                "timezone": "auto",
            },
            timeout=120,
        )
        r.raise_for_status()
        d = pd.DataFrame(r.json()["daily"])
        d["YM"] = d["time"].str[:7]
        m = d.groupby("YM", as_index=False).agg(
            temp_f=("temperature_2m_mean", "mean"),
            humidity_pct=("relative_humidity_2m_mean", "mean"),
            precip_in=("precipitation_sum", "sum"),
            wind_mph=("wind_speed_10m_max", "mean"),
            days_missing=("temperature_2m_mean", lambda s: int(s.isna().sum())),
        )
        m.insert(0, "Site", site)
        frames.append(m)
    w = pd.concat(frames, ignore_index=True)
    w.to_csv(WEATHER_CSV, index=False)
    print(f"Wrote {WEATHER_CSV} ({len(w)} rows; expected 192)")
    print(w.groupby("Site")[["temp_f", "humidity_pct", "precip_in", "wind_mph"]].mean().round(1))


# ---- School calendar ---------------------------------------------------------
def school_year(period):
    start = period.year if period.month >= 7 else period.year - 1
    return f"{start}-{str(start + 1)[2:]}"


def district_in_session(cal, district, sy):
    """Set of in-session weekdays for one district-year."""
    c = cal[(cal.district == district) & (cal.school_year == sy)]
    first = c.loc[c.kind == "first_day", "start"]
    last = c.loc[c.kind == "last_day", "start"]
    if len(first) != 1 or len(last) != 1:
        return None
    days = set(pd.bdate_range(first.iloc[0], last.iloc[0]))
    for _, r in c[c.kind == "closed"].iterrows():
        days -= set(pd.bdate_range(r.start, r.end))
    return days


def nth_weekday(year, month, weekday, n):
    d = pd.Timestamp(year, month, 1)
    return d + pd.Timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))


def last_weekday(year, month, weekday):
    d = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    return d - pd.Timedelta(days=(d.weekday() - weekday) % 7)


def easter(year):
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return pd.Timestamp(year, month, day)


def thanksgiving(year):
    return nth_weekday(year, 11, 3, 4)


def observed(d):
    """Saturday holidays move to Friday, Sunday holidays to Monday."""
    return d + pd.Timedelta(days={5: -1, 6: 1}.get(d.weekday(), 0))


def week_shift(years_back):
    """Whole-week shift nearest to years_back. One shift per year keeps term length intact."""
    return pd.Timedelta(weeks=round(365.2425 * years_back / 7))


def project_rule(r, years_back):
    """Return (start, end) for a template row in an earlier school year, or None."""
    y = r.start.year - years_back
    length = r.end - r.start
    fixed = {
        "labor": lambda: nth_weekday(y, 9, 0, 1),
        "columbus": lambda: nth_weekday(y, 10, 0, 2),
        "statehood": lambda: nth_weekday(y, 8, 4, 3),
        "veterans": lambda: observed(pd.Timestamp(y, 11, 11)),
        "mlk": lambda: nth_weekday(y, 1, 0, 3),
        "mlk2": lambda: nth_weekday(y, 1, 0, 3),
        "presidents": lambda: nth_weekday(y, 2, 0, 3),
        "memorial": lambda: last_weekday(y, 5, 0),
        "goodfriday": lambda: easter(y) - pd.Timedelta(days=2),
    }
    if r.rule in fixed:
        d = fixed[r.rule]()
        return d, d + length
    if r.rule == "newyear":
        d = observed(pd.Timestamp(y, 1, 1))
        return d, d
    if r.rule == "kuhio":
        d = observed(pd.Timestamp(y, 3, 26))
        if d == easter(y) - pd.Timedelta(days=2):
            d += pd.Timedelta(days=3)
        return d, d
    if r.rule in ("election", "election_even"):
        if r.rule == "election_even" and y % 2:
            return None
        d = nth_weekday(y, 11, 0, 1) + pd.Timedelta(days=1)
        return d, d
    if r.rule == "thanks":
        d = thanksgiving(y) + (r.start - thanksgiving(r.start.year))
        return d, d + length
    if r.rule == "easter":
        d = easter(y) + (r.start - easter(r.start.year))
        return d, d + length
    if r.rule == "week":
        d = r.start - week_shift(years_back)
        return d, d + length
    sys.exit(f"Unknown calendar rule: {r.rule}")


def extrapolate_calendars():
    """Project each district's 2026-27 calendar onto 2021-22 through 2025-26."""
    t = pd.read_csv(CAL_TEMPLATES, comment="#", dtype=str)
    t["start"] = pd.to_datetime(t["start"])
    t["end"] = pd.to_datetime(t["end"])
    rows = []
    for k in range(1, 6):
        start_year = 2026 - k
        sy = f"{start_year}-{str(start_year + 1)[2:]}"
        for r in t.itertuples():
            span = project_rule(r, k)
            if span is None:
                continue
            rows.append(
                {
                    "district": r.district,
                    "school_year": sy,
                    "kind": r.kind,
                    "start": span[0],
                    "end": span[1],
                    "label": r.label,
                    "rule": r.rule,
                    "source": f"Extrapolated from {r.district} 2026-27 official calendar",
                }
            )
    return pd.DataFrame(rows)


# Single-day holidays recalculated by rule for documented years (breaks come from the documented dates)
STANDARD_HOLIDAYS = {"labor", "columbus", "veterans", "mlk", "presidents", "memorial", "goodfriday", "kuhio",
                     "statehood", "election", "election_even", "newyear"}


def combine_calendars():
    """Best available calendar for each district-year.

    complete published calendar > documented first/last days and breaks + standard holidays by rule
    > extrapolation from the district's 2026-27 calendar, with any partially documented dates substituted.
    """
    ext = extrapolate_calendars().assign(basis="extrapolated from 2026-27 calendar")
    if not CAL_DOCUMENTED.exists():
        return ext
    doc = pd.read_csv(CAL_DOCUMENTED, comment="#", dtype=str)
    doc["start"] = pd.to_datetime(doc["start"])
    doc["end"] = pd.to_datetime(doc["end"])
    parts = []
    for (dist, sy), e in ext.groupby(["district", "school_year"]):
        g = doc[(doc.district == dist) & (doc.school_year == sy)]
        if g.empty:
            parts.append(e)
        elif (g.status == "complete").all():
            parts.append(g.assign(rule="", basis="published calendar"))
        elif (g.status == "partial").all():
            # Extrapolated calendar with the documented dates substituted: a documented first or last day
            # replaces the extrapolated one, and a documented closure replaces any extrapolated closure it overlaps.
            basis = "extrapolated from 2026-27 calendar, documented dates substituted"
            keep = ~e.kind.isin(set(g.kind) - {"closed"})
            for r in g[g.kind == "closed"].itertuples():
                keep &= ~((e.kind == "closed") & (e.start <= r.end) & (e.end >= r.start))
            parts.append(e[keep].assign(basis=basis))
            parts.append(g.assign(rule="", basis=basis))
        else:
            basis = "documented dates and breaks + standard holidays"
            hol = e[(e.kind == "closed") & e.rule.isin(STANDARD_HOLIDAYS)]
            parts.append(g.assign(rule="", basis=basis))
            parts.append(hol.assign(basis=basis, source="Standard holiday recalculated by rule"))
    return pd.concat(parts, ignore_index=True)


def build_school_table():
    cal = combine_calendars()
    OUT.mkdir(exist_ok=True)
    cal.to_csv(OUT / "calendar_dates_used.csv", index=False)
    sched = pd.read_excel(WORKBOOK, sheet_name="School_calendar")
    rows, missing = [], set()
    for _, r in sched.iterrows():
        p = pd.Period(r.YM, freq="M")
        sy = school_year(p)
        total = len(pd.bdate_range(p.start_time, p.end_time.normalize()))
        shares, counts, srcs = [], [], []
        for d in SITE_DISTRICTS[r.Site]:
            days = district_in_session(cal, d, sy)
            if days is None:
                missing.add((d, sy))
                continue
            n = sum(1 for x in days if x.to_period("M") == p)
            shares.append(n / total)
            counts.append(n)
            s = cal[(cal.district == d) & (cal.school_year == sy)].basis.iloc[0]
            srcs.append(f"{d} {sy}: {s}")
        complete = len(shares) == len(SITE_DISTRICTS[r.Site])
        rows.append(
            {
                "Site": r.Site,
                "YM": r.YM,
                "Weekdays_total": total,
                "Weekdays_in_session": float(np.mean(counts)) if complete else np.nan,
                "school": float(np.mean(shares)) if complete else np.nan,
                "Calendar_source": "; ".join(srcs) if complete else "",
            }
        )
    return pd.DataFrame(rows), sorted(missing)


def cmd_calendar():
    import openpyxl

    OUT.mkdir(exist_ok=True)
    tab, missing = build_school_table()
    tab.to_csv(SCHOOL_CSV, index=False)
    done = int(tab.school.notna().sum())
    print(f"Site-months filled: {done}/{len(tab)}")
    if missing:
        print("Calendars still needed:")
        for d, sy in missing:
            print(f"  {d}  {sy}")
    wb = openpyxl.load_workbook(WORKBOOK)
    ws = wb["School_calendar"]
    key = {(r.Site, r.YM): r for r in tab.itertuples()}
    for row in range(2, ws.max_row + 1):
        r = key[(ws.cell(row, 1).value, ws.cell(row, 3).value)]
        if not np.isnan(r.school):
            ws.cell(row, 5).value = r.Weekdays_in_session
            ws.cell(row, 7).value = r.Calendar_source
    path = OUT / "Companion_Model_Input_calendar_filled.xlsx"
    wb.save(path)
    print(f"Wrote {SCHOOL_CSV} and {path}")


# ---- Predictors --------------------------------------------------------------
def load_market_xls():
    """BTS Data Elements 'Destination Airport' .xls files (T-100 Market). Used only to fill lead-in months."""
    files = sorted(glob.glob(str(T100_DIR / "*.xls")))
    if not files:
        sys.exit(f"No BTS .xls files in {T100_DIR}")
    frames, seen = [], set()
    for f in files:
        title = Path(f).read_text(encoding="latin-1")[:300]
        if not title.lstrip("<B>").startswith(ARRIVAL_MEASURE) or "(Destination Airport)" not in title:
            sys.exit(f"STOPPED: {f} is not a {ARRIVAL_MEASURE} destination-airport file.")
        site = [s for s, name in AIRPORT_TITLES.items() if name in title]
        if len(site) != 1 or site[0] in seen:
            sys.exit(f"STOPPED: {f} has an unexpected or duplicate airport.")
        seen.add(site[0])
        d = pd.read_html(f, thousands=",")[0]
        d = d[d["Month"].astype(str) != "TOTAL"]
        frames.append(
            pd.DataFrame(
                {
                    "Site": site[0],
                    "YM": d["Year"].astype(int).astype(str) + "-" + d["Month"].astype(int).astype(str).str.zfill(2),
                    "arrivals": pd.to_numeric(d["DOMESTIC"]),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_arrivals():
    """Domestic passengers arriving at each site's airport: BTS T-100 Domestic Segment (U.S. carriers).

    Months the Segment file lacks (only the Jan-Feb 2022 lead-in for exploratory lags) are filled from
    T-100 Market counts scaled by each airport's median Segment/Market ratio, and a note is printed.
    """
    if not T100_SEGMENT.exists():
        sys.exit(f"Missing {T100_SEGMENT}")
    seg = pd.read_csv(T100_SEGMENT, dtype={"YM": str}, comment="#")
    airports = {v["airport"]: k for k, v in SITES.items()}
    a = seg[seg.DEST.isin(airports)].assign(Site=lambda d: d.DEST.map(airports))
    a = a[["Site", "YM"]].assign(arrivals=seg.loc[a.index, "Arr_pax"].astype(float))
    months = list(pd.period_range(START[:7], END[:7], freq="M").astype(str))
    missing = sorted(set(months) - set(a.YM))
    if missing:
        mk = load_market_xls()
        ratio = (a.merge(mk, on=["Site", "YM"], suffixes=("", "_m"))
                 .assign(r=lambda d: d.arrivals / d.arrivals_m).groupby("Site").r.median())
        fill = mk[mk.YM.isin(missing)].copy()
        fill["arrivals"] = fill.arrivals * fill.Site.map(ratio)
        print(f"NOTE: Segment data lack {', '.join(missing)}; filled from T-100 Market x airport Segment/Market ratio "
              f"({', '.join(f'{k} {v:.3f}' for k, v in ratio.items())}).")
        a = pd.concat([a, fill[["Site", "YM", "arrivals"]]], ignore_index=True)
    a = a[a.YM.isin(months)]
    if a.groupby("Site").YM.nunique().reindex(list(SITES)).fillna(0).lt(len(months)).any():
        sys.exit("STOPPED: air arrivals missing for some site-months.")
    if (a.arrivals <= 0).any():
        sys.exit("STOPPED: zero arrivals; log is undefined.")
    a["log_arrivals"] = np.log(a.arrivals)
    return a[["Site", "YM", "log_arrivals"]]


def load_predictors():
    for p, how in [(WEATHER_CSV, "weather"), (SCHOOL_CSV, "calendar")]:
        if not p.exists():
            sys.exit(f"Missing {p}. Run: python companion_models.py {how}")
    w = pd.read_csv(WEATHER_CSV)
    if w.days_missing.sum():
        sys.exit("Weather has missing days; see weather_monthly.csv")
    s = pd.read_csv(SCHOOL_CSV)[["Site", "YM", "school"]]
    x = w.merge(load_arrivals(), on=["Site", "YM"], how="left").merge(s, on=["Site", "YM"], how="left")
    cols = list(PREDICTORS)
    bad = x[x[cols].isna().any(axis=1)]
    if len(x) != 192 or len(bad):
        print(bad.groupby("Site").YM.agg(["min", "max", "size"]))
        print("Columns with gaps:", bad[cols].isna().sum().to_dict())
        sys.exit("STOPPED: predictors are incomplete. Results not produced.")
    return x[["Site", "YM"] + cols]


# ---- Models ------------------------------------------------------------------
ALPHA_FLOOR = 1e-6  # near-Poisson limit for dispersion


def fit_nb(df, extra, fe_extra=()):
    """NB2 with log link; dispersion by profile likelihood, then HAC errors within site.

    Profiling keeps alpha positive, so low-count models whose dispersion is near zero
    still fit (the estimate sits at the Poisson boundary instead of failing).
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy.optimize import minimize_scalar

    df = df.sort_values(["Site", "YM"]).reset_index(drop=True)
    terms = list(PREDICTORS) + list(extra) + ["C(Site)", "C(Month)"] + list(fe_extra)
    formula = "Detected ~ " + " + ".join(terms)
    offset = np.log(df.Tested)

    def model(alpha):
        fam = sm.families.NegativeBinomial(alpha=alpha, link=sm.families.links.Log())
        return smf.glm(formula, data=df, family=fam, offset=offset)

    def neg_llf(log_alpha):
        return -model(np.exp(log_alpha)).fit(maxiter=200).llf

    opt = minimize_scalar(
        neg_llf, bounds=(np.log(ALPHA_FLOOR), np.log(50.0)), method="bounded", options={"xatol": 1e-5}
    )
    alpha = float(np.exp(opt.x))
    if alpha < 1e-4:  # flat near the boundary: report the limit itself
        alpha = ALPHA_FLOOR
    groups = df.Site.astype("category").cat.codes.values
    res = model(alpha).fit(
        maxiter=500, cov_type="hac-panel", cov_kwds={"groups": groups, "maxlags": HAC_LAGS}
    )
    if not res.converged or not np.isfinite(res.bse).all():
        raise RuntimeError("NB fit did not converge")
    return res, alpha, df


def run_one(label, analysis, df, extra=None, fe_extra=()):
    extra = extra or {}
    res, alpha, used = fit_nb(df, list(extra), fe_extra)
    rows = []
    for name, (plabel, mult) in {**PREDICTORS, **extra}.items():
        b, se = res.params[name] * mult, res.bse[name] * mult
        rows.append(
            {
                "Outcome": label,
                "Analysis": analysis,
                "Predictor": plabel,
                "RR": np.exp(b),
                "CI_low": np.exp(b - 1.959964 * se),
                "CI_high": np.exp(b + 1.959964 * se),
                "P": res.pvalues[name],
            }
        )
    diag = {
        "Outcome": label,
        "Analysis": analysis,
        "N": int(res.nobs),
        "Detected": int(used.Detected.sum()),
        "Tested": int(used.Tested.sum()),
        "alpha": alpha,
        "alpha_at_poisson_limit": alpha <= ALPHA_FLOOR,
        "converged": bool(res.converged),
    }
    return rows, diag


def cmd_models(allow_totals_mismatch=False):
    OUT.mkdir(exist_ok=True)
    book = pd.ExcelFile(WORKBOOK)
    main = book.parse("Model_data")
    for p, (det, tst) in EXPECTED_TOTALS.items():
        s = main[main.Pathogen == p]
        if (s.Detected.sum(), s.Tested.sum()) != (det, tst) and not allow_totals_mismatch:
            sys.exit(f"STOPPED: {p} totals do not match the expected workbook totals.")
    x = load_predictors()
    join = lambda d: d.merge(x, on=["Site", "YM"], how="left", validate="m:1")
    main = join(main)
    kids = join(book.parse("Model_data_children"))
    co = join(book.parse("Model_coinfection"))
    u5 = join(book.parse("Model_coinfection_U5_RP"))

    specs = []
    drops = [
        ("Main", lambda d: d),
        ("Excl. low-volume months", lambda d: d[d.Low_volume_month == 0]),
        ("Excl. Mar–Aug 2022", lambda d: d[d.Mar_Aug_2022 == 0]),
    ]
    for analysis, f in drops:
        for p in PATHOGENS:
            specs.append((p, analysis, f(main[main.Pathogen == p]), None, ()))
        specs.append(("Coinfection", analysis, f(co), COINF_COVARIATES, ()))
    # Respiratory season-year (July-June) fixed effects
    for p in PATHOGENS:
        specs.append((p, "Plus season-year effects", main[main.Pathogen == p], None, ["C(Season)"]))
    specs.append(("Coinfection", "Plus season-year effects", co, COINF_COVARIATES, ["C(Season)"]))
    for p in PATHOGENS:
        specs.append((p, "Children ≤18 y", kids[kids.Pathogen == p], None, ()))
    specs.append(("Coinfection", "Syndromic panels, ≤5 y", u5, None, ()))

    all_rows, diags = [], []
    for label, analysis, df, extra, fe_extra in specs:
        r, d = run_one(label, analysis, df, extra, fe_extra)
        all_rows += r
        diags.append(d)
        print(f"{label:12s} {analysis:26s} N={d['N']:3d} alpha={d['alpha']:.3f}")

    t = pd.DataFrame(all_rows)
    t["RR (95% CI)"] = t.apply(lambda r: f"{r.RR:.2f} ({r.CI_low:.2f}–{r.CI_high:.2f})", axis=1)
    t["P value"] = t.P.map(lambda p: "<.001" if p < 0.001 else f"{p:.3f}")
    with pd.ExcelWriter(OUT / "results_table.xlsx") as w:
        t[["Outcome", "Analysis", "Predictor", "RR (95% CI)", "P value"]].to_excel(w, sheet_name="Results", index=False)
        t.to_excel(w, sheet_name="Unrounded", index=False)
        pd.DataFrame(diags).to_excel(w, sheet_name="Model_checks", index=False)

    pk = ["statsmodels", "pandas", "numpy", "scipy", "patsy", "openpyxl", "requests", "lxml", "matplotlib"]
    vers = {p: version(p) for p in pk}
    (OUT / "package_versions.txt").write_text(
        f"python=={platform.python_version()}\n" + "".join(f"{k}=={v}\n" for k, v in vers.items()),
        encoding="utf-8",
    )
    (OUT / "methods_text.txt").write_text(
        "Monthly detections of each outcome were modeled with negative binomial (NB2) regression "
        "with dispersion estimated by profile likelihood, with the log of tests as the offset and fixed effects for "
        "site and calendar month. Predictors were monthly mean temperature, relative humidity, "
        "total precipitation and maximum wind (Open-Meteo, hospital coordinates); log monthly "
        "domestic passenger arrivals (Bureau of Transportation Statistics T-100 Domestic Segment, U.S. carriers); and the "
        "proportion of weekdays that schools near each site were in session. School calendars used published historical "
        "first and last student days and breaks, with standard holidays added by rule; district-years without a historical "
        "calendar were extrapolated from the district's official 2026-27 calendar (holidays recalculated for each year, "
        "Thanksgiving- and Easter-linked breaks kept relative to those holidays, and other dates moved back by whole "
        "weeks). The share near Fort Bragg was the "
        "mean of Department of Defense and Cumberland County schools. Coinfection models also adjusted "
        "for the share of tests that were syndromic panels and the share from children aged 5 "
        f"years or younger. Standard errors were Newey-West panel estimates with {HAC_LAGS} monthly "
        "lags within site. Sensitivity analyses excluded four low-volume site-months, excluded "
        "March-August 2022, added respiratory season-year (July-June) fixed effects, and restricted "
        "the pathogen models to children aged 18 years or younger; coinfections were also modeled in syndromic panels "
        f"from children aged 5 years or younger. Analyses used Python {platform.python_version()} "
        f"and statsmodels {vers['statsmodels']}.\n",
        encoding="utf-8",
    )
    print(f"\nWrote results_table.xlsx, package_versions.txt, methods_text.txt to {OUT}")


# ---- Figures -----------------------------------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OUTCOME_ORDER = ["SARS-CoV-2", "Influenza A", "RSV", "RV/EV", "Coinfection"]
PREDICTOR_ORDER = [v[0] for v in PREDICTORS.values()]
SHORT = {
    "Temperature, per 5 °F": "Temperature\n(per 5 °F)",
    "Relative humidity, per 10 points": "Humidity\n(per 10 points)",
    "Precipitation, per 1 inch": "Precipitation\n(per 1 inch)",
    "Maximum wind, per 5 mph": "Maximum wind\n(per 5 mph)",
    "Domestic air arrivals, per 10% more": "Air arrivals\n(per 10% more)",
    "School in session, full month vs none": "School in session\n(full month vs none)",
}
SITE_COLORS = dict(zip(["TAMC", "MAMC", "BAMC", "WAMC"], SERIES))
SITE_MARKERS = dict(zip(["TAMC", "MAMC", "BAMC", "WAMC"], ["o", "s", "^", "D"]))
ANALYSES = ["Main", "Excl. low-volume months", "Excl. Mar–Aug 2022", "Plus season-year effects", "Children ≤18 y",
            "Syndromic panels, ≤5 y"]
ANALYSIS_MARKERS = ["o", "s", "^", "P", "D", "v"]


def style_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=3, labelsize=8)


def log_ticks(ax, lo, hi):
    """Plain-number ticks on a log axis, wide enough for every interval."""
    from matplotlib.ticker import FixedLocator, NullLocator

    lo, hi = min(lo, 1.0), max(hi, 1.0)
    pad = (np.log(hi) - np.log(lo)) * 0.08 + 0.01
    ax.set_xscale("log")
    ax.set_xlim(lo * np.exp(-pad), hi * np.exp(pad))
    nice = [0.1, 0.25, 0.5, 0.67, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0]
    left, right = lo * np.exp(-pad), hi * np.exp(pad)
    width = np.log(right) - np.log(left)
    ticks = [1.0]
    for t in sorted((t for t in nice if left <= t <= right and t != 1.0), key=lambda t: -abs(np.log(t))):
        if all(abs(np.log(t) - np.log(u)) >= 0.24 * width for u in ticks):
            ticks.append(t)
    ticks.sort()
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])


def save_fig(fig, name, out):
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"  {name}.png / .pdf")


def forest_grid(t, name, analyses, out, note):
    import matplotlib.pyplot as plt

    n_a = len(analyses)
    fig, axes = plt.subplots(
        5, 6, figsize=(10.5, 1.15 * 5 * (1 if n_a == 1 else 1.55) + 1.3), sharey="row", squeeze=False
    )
    for c, pred in enumerate(PREDICTOR_ORDER):
        sub_p = t[(t.Predictor == pred) & t.Analysis.isin(analyses)]
        lo, hi = sub_p.CI_low.min(), sub_p.CI_high.max()
        for r, outcome in enumerate(OUTCOME_ORDER):
            ax = axes[r, c]
            ax.axvline(1, color=MUTED, lw=0.9, zorder=1)
            for i, a in enumerate(analyses):
                row = sub_p[(sub_p.Outcome == outcome) & (sub_p.Analysis == a)]
                if row.empty:
                    continue
                row = row.iloc[0]
                color = SERIES[ANALYSES.index(a)] if n_a > 1 else INK
                y = (n_a - 1) / 2 - i
                sig = row.P < 0.05
                ax.plot([row.CI_low, row.CI_high], [y, y], color=color, lw=1.5, solid_capstyle="round", zorder=2)
                ax.plot(
                    row.RR, y, ANALYSIS_MARKERS[ANALYSES.index(a)], ms=6, color=color,
                    mfc=color if sig else "white", mew=1.3, zorder=3,
                )
            ax.set_ylim(-(n_a / 2 + 0.1), n_a / 2 + 0.1)
            ax.set_yticks([])
            style_axes(ax)
            log_ticks(ax, lo, hi)
            if r == 0:
                ax.set_title(SHORT[pred], fontsize=9, color=INK, pad=8)
            if c == 0:
                ax.set_ylabel(outcome, rotation=0, ha="right", va="center", fontsize=9.5, color=INK, labelpad=8)
    bottom = 0.11 if n_a == 1 else 0.115
    fig.tight_layout(rect=(0, bottom, 1, 1), w_pad=1.2)
    label_y = 0.055 if n_a == 1 else 0.08
    fig.text(0.5, label_y, "Adjusted rate ratio with 95% CI (log scale; separate range for each predictor)", fontsize=9.5, color=INK, ha="center")
    fig.text(0.5, 0.012, note, fontsize=8, color=MUTED, ha="center")
    if n_a > 1:
        handles = [
            plt.Line2D([], [], color=SERIES[ANALYSES.index(a)], marker=ANALYSIS_MARKERS[ANALYSES.index(a)], lw=1.5, ms=6, label=a)
            for a in analyses
        ]
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.03), labelcolor=INK)
    save_fig(fig, name, out)


def cmd_figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42})
    path = OUT / "results_table.xlsx"
    if not path.exists():
        sys.exit("Missing results_table.xlsx. Run: python companion_models.py models")
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    t = pd.read_excel(path, sheet_name="Unrounded")
    t = t[t.Predictor.isin(PREDICTOR_ORDER)]
    book = pd.ExcelFile(WORKBOOK)

    # 1. Main associations
    forest_grid(t, "figure1_main_rate_ratios", ["Main"], fig_dir, "Filled markers: P < .05; open markers: P ≥ .05.")

    # 2. Sensitivity analyses
    forest_grid(t, "figure2_sensitivity_analyses", ANALYSES, fig_dir, "Filled markers: P < .05; open markers: P ≥ .05. Children ≤18 y: the four pathogens; ≤5-year syndromic panels: coinfections.")

    # 3. Predictors by site and calendar month
    x = load_predictors()
    x["Month"] = x.YM.str[5:].astype(int)
    x["arrivals_k"] = np.exp(x.log_arrivals) / 1000
    x["school_pct"] = x.school * 100
    panels = [
        ("temp_f", "Temperature (°F)", False), ("humidity_pct", "Relative humidity (%)", False),
        ("precip_in", "Precipitation (inches/month)", False), ("wind_mph", "Maximum wind (mph)", False),
        ("arrivals_k", "Domestic air arrivals (thousands, log scale)", True), ("school_pct", "Weekdays in session (%)", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True)
    m = x.groupby(["Site", "Month"], as_index=False)[[p[0] for p in panels]].mean()
    for ax, (col, title, logy) in zip(axes.ravel(), panels):
        for site in SITE_COLORS:
            d = m[m.Site == site].sort_values("Month")
            ax.plot(d.Month, d[col], color=SITE_COLORS[site], lw=2, marker=SITE_MARKERS[site], ms=4.5,
                    mec="white", mew=0.7, label=site, solid_capstyle="round")
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        style_axes(ax)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(list("JFMAMJJASOND"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_fig(fig, "figure3_predictors_by_site", fig_dir)

    # 4. Pooled monthly positivity (all four sites combined)
    main = book.parse("Model_data")
    co = book.parse("Model_coinfection").assign(Pathogen="Coinfection")
    d = pd.concat([main, co], ignore_index=True)
    p = d.groupby(["Pathogen", "YM"], as_index=False)[["Detected", "Tested"]].sum()
    p["pos"] = 100 * p.Detected / p.Tested
    p["date"] = pd.to_datetime(p.YM + "-01")
    small = int(((p.Detected > 0) & (p.Detected < 11)).sum())
    fig, axes = plt.subplots(5, 1, figsize=(7.5, 8.2), sharex=True)
    for ax, outcome in zip(axes, OUTCOME_ORDER):
        q = p[p.Pathogen == outcome].sort_values("date")
        ax.plot(q.date, q.pos, color=SERIES[0], lw=2, solid_capstyle="round")
        ax.set_ylim(bottom=0)
        what = "tests with ≥2 organisms" if outcome == "Coinfection" else "tests positive"
        ax.set_title(f"{outcome} (% of {what})", fontsize=9.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        style_axes(ax)
    fig.tight_layout()
    save_fig(fig, "figure4_pooled_positivity", fig_dir)
    if small:
        print(f"  NOTE: figure 4 includes {small} pooled months with fewer than 11 detections; check before publishing.")
    print(f"Figures are in {fig_dir}")


# ---- Partial-regression (added-variable) figures ------------------------------
PARTIAL_VARS = {
    "temp_f": ("Temperature", "per +1 °F", 1.0, "Temperature (residual °F)"),
    "humidity_pct": ("Humidity", "per +1 point", 1.0, "Humidity (residual points)"),
    "log_arrivals": ("Air arrivals", "per 10% more", np.log(1.10), "Air arrivals (residual log passengers)"),
    "school": ("School in session", "full month vs none", 1.0, "School in session (residual share)"),
}
AGE_GROUPS = ["All ages", "Children ≤18 y", "Adults >18 y"]
AGE_COLORS = dict(zip(AGE_GROUPS[1:], SERIES[:2]))
ADJUST_FOR_TESTS = True  # keep log tests in the model so testing volume is not read as an effect


def partial_data():
    """Monthly detections summed over the four pathogens, per site, by age group."""
    book = pd.ExcelFile(WORKBOOK)
    keys = ["Site", "YM", "Month"]
    every = book.parse("Model_data").groupby(keys, as_index=False)[["Detected", "Tested"]].sum()
    kids = book.parse("Model_data_children").groupby(keys, as_index=False)[["Detected", "Tested"]].sum()
    adults = every.merge(kids, on=keys, suffixes=("", "_k"))
    adults["Detected"] -= adults.pop("Detected_k")
    adults["Tested"] -= adults.pop("Tested_k")
    if (adults[["Detected", "Tested"]] < 0).any().any():
        sys.exit("STOPPED: children's counts exceed all-age counts.")
    x = load_predictors()
    return {
        g: d.merge(x, on=["Site", "YM"], validate="1:1").sort_values(["Site", "YM"]).reset_index(drop=True)
        for g, d in zip(AGE_GROUPS, (every, kids, adults))
    }


def partial_model(df):
    import statsmodels.formula.api as smf

    extra = " + log_tests" if ADJUST_FOR_TESTS else ""
    d = df.assign(log_tests=np.log(df.Tested))
    formula = "Detected ~ " + " + ".join(PREDICTORS) + extra + " + C(Site) + C(Month)"
    groups = d.Site.astype("category").cat.codes.values
    res = smf.ols(formula, data=d).fit(cov_type="hac-panel", cov_kwds={"groups": groups, "maxlags": HAC_LAGS})
    return res, d, formula


def residual_pair(d, formula, target):
    """Frisch-Waugh residuals of detections and of one predictor on everything else."""
    import statsmodels.formula.api as smf

    rhs = " + ".join(t.strip() for t in formula.split("~")[1].split("+") if t.strip() != target)
    return smf.ols(f"{target} ~ {rhs}", data=d).fit().resid, smf.ols(f"Detected ~ {rhs}", data=d).fit().resid


def cmd_partial():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42})
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = partial_data()
    rows, fits = [], {}
    for g, df in data.items():
        res, d, formula = partial_model(df)
        fits[g] = (res, d, formula)
        for name, (label, unit, mult, _) in {**PARTIAL_VARS, "precip_in": ("Precipitation", "per +1 inch", 1.0, ""), "wind_mph": ("Maximum wind", "per +1 mph", 1.0, "")}.items():
            b, se = res.params[name] * mult, res.bse[name] * mult
            rows.append(
                {"Age group": g, "Predictor": label, "Unit": unit, "Change in monthly detections": b,
                 "CI_low": b - 1.959964 * se, "CI_high": b + 1.959964 * se, "P": res.pvalues[name],
                 "N": int(res.nobs), "Adj_R2": res.rsquared_adj}
            )
    out = pd.DataFrame(rows)
    out.to_excel(OUT / "partial_regression_results.xlsx", index=False)

    def panel(ax, groups, color_for):
        lo, hi = [], []
        for g in groups:
            res, d, formula = fits[g]
            xr, yr = residual_pair(d, formula, ax._var)
            c = color_for(g)
            ax.scatter(xr, yr, s=15 if len(groups) > 1 else 22, color=c, alpha=0.45, linewidths=0, zorder=2)
            slope = res.params[ax._var]
            span = np.array([xr.min(), xr.max()])
            mult = PARTIAL_VARS[ax._var][2]
            p = res.pvalues[ax._var]
            ptxt = "P<.001" if p < 0.001 else f"P={p:.3f}"
            label = f"{g}: {slope * mult:+.1f} ({ptxt})" if len(groups) > 1 else f"{slope * mult:+.1f} ({ptxt})"
            ax.plot(span, slope * span, color=c if len(groups) > 1 else INK, lw=2, zorder=3, label=label, solid_capstyle="round")
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + 0.2 * (top - bottom))  # room for the legend above the points
        ax.axhline(0, color=GRID, lw=0.8, zorder=1)
        ax.axvline(0, color=GRID, lw=0.8, zorder=1)
        ax.grid(False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)

    def draw(groups, name, y_note):
        fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
        for ax, var in zip(axes, PARTIAL_VARS):
            ax._var = var
            panel(ax, groups, (lambda g: SERIES[0]) if len(groups) == 1 else AGE_COLORS.get)
            label, unit, _, xlabel = PARTIAL_VARS[var]
            ax.set_title(f"{label} ({unit})", fontsize=10, color=INK)
            ax.set_xlabel(xlabel, fontsize=9, color=INK)
            ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
        axes[0].set_ylabel("Detections (residual)", fontsize=9, color=INK)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.text(0.5, 0.012, y_note, fontsize=8.5, color=MUTED, ha="center")
        save_fig(fig, name, fig_dir)

    note = ("Added-variable plots: detections across four pathogens, adjusted for site, calendar month, "
            + ("log tests, " if ADJUST_FOR_TESTS else "")
            + "and all other predictors. Legend: change in monthly detections.")
    draw(["All ages"], "figure5_partial_regression_all_ages", note)
    draw(AGE_GROUPS[1:], "figure6_partial_regression_by_age", note)
    print(f"Wrote partial_regression_results.xlsx and figures 5-6 to {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["weather", "calendar", "models", "figures", "partial"])
    step = ap.parse_args().step
    {"weather": cmd_weather, "calendar": cmd_calendar, "models": cmd_models, "figures": cmd_figures, "partial": cmd_partial}[step]()
