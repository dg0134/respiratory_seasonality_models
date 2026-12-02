# Respiratory pathogens, weather, air travel and school terms

Analysis code for the weather, air-travel and school-term models in the companion paper on post-pandemic respiratory
virus seasonality at four U.S. Army medical centers (March 2022 to February 2026).

Monthly detections of SARS-CoV-2, influenza A, RSV, rhinovirus/enterovirus and coinfections are modeled with negative
binomial (NB2) regression, using log tests as an offset and site and calendar-month fixed effects. Standard errors are
panel Newey-West. The predictors are temperature, relative humidity, precipitation, maximum wind, log domestic air
arrivals, and the share of weekdays that schools were in session.

*The views expressed are those of the authors and do not reflect the official policy or position of the Department of the Army, the Department of Defense, or the U.S. Government.*

| File | Contents |
|---|---|
| `companion_models.py` | Primary analysis: weather download, school calendars, models and sensitivity analyses, figures |
| `exploratory_models.py` | Exploratory analyses: lags, children vs adults, site-specific estimates, humidity and seasonality variants, predictor overlap, event windows |
| `calendar_templates.csv` | Each district's 2026-27 calendar, with the rule used to carry each date back to earlier years |
| `calendar_documented.csv` | Historical calendar dates used for 2021-22 to 2025-26, with sources |
| `requirements.txt` | Package versions used for the published results |

## Setup

Python 3.13.

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS/Linux
    pip install -r requirements.txt

## Input data

These files go in `data/` and are not included in the repository.

1. **`data/Companion_Model_Input_Monthly_Counts.xlsx`**: monthly test and detection counts by site. This file is
   not distributed because some cells have fewer than 11 counts. It is available from the corresponding author on
   reasonable request, subject to Defense Health Agency data-release requirements. The scripts read these sheets:

   | Sheet | One row per | Columns used |
   |---|---|---|
   | `Model_data` | site × month × pathogen, all ages | `Site`, `YM` (YYYY-MM), `Month`, `Season`, `Pathogen`, `Tested`, `Detected`, `Low_volume_month`, `Mar_Aug_2022` |
   | `Model_data_children` | site × month × pathogen, age ≤18 years | same as `Model_data` |
   | `Model_coinfection` | site × month, multiplex tests | as above, plus `RP_share_pct` and `Age_le5_share_pct` |
   | `Model_coinfection_U5_RP` | site × month, syndromic panels, age ≤5 years | as `Model_coinfection`, without the two share columns |
   | `School_calendar` | site × month | `Site` (column A), `YM` (column C); the script fills columns E and G |

2. **`data/t100_segment_monthly.csv`**: domestic passengers arriving at each site's airport, from the Bureau of
   Transportation Statistics T-100 Domestic Segment (U.S. Carriers) monthly data
   (https://www.transtats.bts.gov). Download March 2022 to February 2026, keep rows whose `DEST` is HNL, SEA, SAT
   or FAY, and sum `PASSENGERS` by `DEST` and month. The file needs the columns `DEST`, `YM` (YYYY-MM) and
   `Arr_pax`.

3. **`data/t100/*.xls`** (exploratory lag models only): T-100 Market passengers by destination airport, downloaded
   from TranStats Data Elements (https://www.transtats.bts.gov/Data_Elements.aspx; Passengers, all carriers,
   destination airport) for each of HNL, SEA, SAT and FAY. They fill January and February 2022, which the lag
   models need. Each value is scaled by that airport's median Segment-to-Market ratio, and the script prints a note
   when it does this.

Weather is downloaded from the Open-Meteo historical archive (https://open-meteo.com) by the scripts.

## Run

From the repository folder:

    python companion_models.py weather     # daily weather -> monthly means
    python companion_models.py calendar    # school-day share for each site-month
    python companion_models.py models      # all models -> outputs/results_table.xlsx
    python companion_models.py figures
    python companion_models.py partial     # linear added-variable plots

    python exploratory_models.py weather   # weather from Jan 2022, with absolute humidity
    python exploratory_models.py check     # every line must say PASS
    python exploratory_models.py run
    python exploratory_models.py windows   # school-start and travel-season event windows

`check` verifies the input totals and confirms that the primary models reproduce `results_table.xlsx`. The
`models` step stops without writing results if any site-month is missing a predictor.

Main outputs, all in `outputs/`:
- `results_table.xlsx`: rate ratios, 95% CIs and P values for every model, with model checks.
- `calendar_dates_used.csv`: every school date used and its basis.
- `package_versions.txt`.
- `exploratory/exploratory_results.xlsx` and `exploratory/event_window_results.xlsx`.

## Building school calendars for other locations

The school predictor is the share of weekdays in each month on which schools serving the site were in session. To
build it for a different site or district:

1. **Choose the districts.** List the districts serving each site in `SITE_DISTRICTS` in `companion_models.py`. A
   site with more than one district gets the unweighted mean of their shares; Fort Bragg here uses DoDEA and
   Cumberland County Schools.

2. **Record a current calendar in `calendar_templates.csv`.** Add one row for the first student day
   (`first_day`), one for the last (`last_day`), and one `closed` row for every weekday or run of weekdays without
   students. Give each row a `rule`, which sets how the date is carried back to earlier years:
   - `week`: moved back by the whole number of weeks closest to the number of years, so it stays on the same
     weekday (first and last days, fall, winter and spring breaks, teacher workdays).
   - `thanks` and `easter`: kept at the same offset from Thanksgiving or Easter.
   - Fixed holidays, recalculated for each year: `labor`, `columbus`, `veterans`, `newyear`, `mlk`, `presidents`,
     `goodfriday`, `memorial`, `election` and `election_even` (even years only), and the Hawaii holidays
     `statehood` and `kuhio`. Add new rules in `project_rule()`.

3. **Add historical calendars in `calendar_documented.csv`** when you can find them. Use `status=complete` when
   every no-school weekday of that year is listed. Use `status=documented` when only the first and last days and
   the major breaks are known; single-day holidays are then added by rule from the template. Record the source of
   each row. Use `status=partial` when only a few dates are known (for example, the first day): the year is
   extrapolated from the template and the listed dates replace the extrapolated ones.

4. **Check precedence.** For each district-year the script uses a complete calendar if there is one, then
   documented dates plus rule-based holidays, then extrapolation from the template (with any partial dates
   substituted).

5. **Run `python companion_models.py calendar`** and review `outputs/calendar_dates_used.csv`. Check the
   extrapolated years in particular, because district calendars change from year to year.

To change the study window, edit `START` and `END`. The extrapolation in `extrapolate_calendars()` assumes a
2026-27 template and goes back five school years.

## Calendar sources

Templates (2026-27 official calendars, accessed 9 November 2026):
- Hawaii State Department of Education: https://hawaiipublicschools.org/wp-content/uploads/2026-27-Official-School-Calendar-amended.pdf
- Clover Park School District: https://www.cloverpark.k12.wa.us/375339_2
- Fort Sam Houston Independent School District: https://www.fshisd.net/district-calendar
- Cumberland County Schools: https://www.ccs.k12.nc.us/page/districts-board-approved-calendars/
- DoDEA Fort Bragg schools: https://www.dodea.edu/americas/mid-atlantic/fort-bragg-schools

Historical dates are listed with their sources in `calendar_documented.csv`.
