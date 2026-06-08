# decisions.md — Chronis Behavioral Insight Engine

## Overview
This document explains every significant design choice, the assumptions behind it,
and where the system will fail. It is intended to be read alongside `insight_engine.py`.

---

## Component 1 — Pattern Discovery

**Method:** `scipy.stats.linregress` on day-number vs metric value.

**Why linear regression?**
30 days is too short a window to justify ARIMA, STL decomposition, or any
seasonality-aware model. A line captures "is this metric going up or down?"
which is the only question worth asking over such a short horizon. The slope
(units/day) and R² (proportion of variance explained) together tell us both
the *direction* and the *strength* of the trend.

**Significance threshold:** |slope / mean| ≥ 0.4 %/day
A change smaller than 0.4 % per day compounds to < 13 % over the full month.
Below that, the "trend" is practically indistinguishable from daily noise.

---

## Component 2 — Anomaly Detection

**Method:** Per-metric z-score: `z = (value − mean) / std`

**Threshold:** |z| ≥ 2.0  (~top/bottom 2.3 % of a normal distribution)

**Why z-score over IQR?**
IQR is more robust to outliers in the *distribution* but is less interpretable
("1.5× IQR" carries no probabilistic meaning). Z-score maps directly to
"this day was X standard deviations from normal" — language a non-technical
reader can understand. Given that each user's 30-day window is the entire
reference period, the std is a reasonable proxy for their personal baseline.

**Why not rolling-window z-score?**
With only 30 days, a 7-day rolling window loses 7 observations at each end
and can produce misleading baselines near anomalous runs. Global per-user
stats are more stable at this sample size.

**Contextual neighbour window:** The anomaly record includes a ±3 day local
average so analysts can quickly distinguish a single-day spike from a
multi-day disruption.

---

## Component 3 — Insight Generation

**Format:** Every insight contains:
- `insight` — one human-readable sentence
- `confidence` — float in [0.30, 0.90]
- `evidence` — first-half vs second-half average, slope %/day, R², p-value

**Confidence formula:**
```
confidence = 0.30 + R² × 0.45 + p_factor × 0.15
```
where `p_factor = max(0, 1 − p_value × 10)`.

Rationale:
- Floor of 0.30 because any published insight carries irreducible uncertainty.
- R² contributes up to 0.45 — the dominant term, since R² measures how much
  of the variance the trend actually explains.
- p-value contributes up to 0.15 — a secondary guard against weak statistical
  significance. At p=0.10, p_factor=0 and it contributes nothing.
- Ceiling of 0.90 because 30 days of noisy behavioural data never justifies
  near-certainty.

---

## Component 4 — Abstention

**Threshold:** R² < 0.10

A model with R² < 0.10 explains less than 10 % of the variance. In that
regime, the trend line is mostly fitting noise, and any insight derived from
it would be misleading. The system records an abstention with the reason
rather than suppressing the metric silently — this lets downstream consumers
know the data was inspected, not ignored.

**Minimum sample size:** 7 days
Fewer than 7 observations produce unreliable regression statistics. The
engine refuses analysis entirely and logs a warning.

---

## Assumptions

1. **Data quality:** The CSV is well-formed; negative values or NaNs are not
   handled (would require imputation logic).
2. **Stationarity:** We assume no within-month seasonality (e.g. weekday
   vs weekend effects). With 30 days this is an acceptable simplification.
3. **Independence:** Each user's rows are treated as independent. Cross-user
   comparisons are not made.
4. **Linear trends:** Quadratic or plateau patterns will appear noisy and may
   trigger abstention even when a real change occurred.
5. **Normality for z-scores:** The anomaly detector assumes roughly normal
   per-metric distributions. Highly skewed metrics (e.g. exercise_minutes with
   many near-zero days) may produce false positives or negatives.

---

## Strengths

- All insights cite numeric evidence — not vague qualitative labels.
- Abstention is a first-class output, not a silent omission.
- Confidence scores have a documented, reproducible formula.
- Anomalies are explained in plain English with context.
- Single-command execution; no external services required.

---

## Failure Modes

| Scenario | What happens | Mitigation |
|---|---|---|
| Noisy data (R² ≈ 0) | Abstention recorded; no false insight | Tunable `MIN_R2_FOR_INSIGHT` |
| Very short window (< 7 days) | Analysis refused with warning | `MIN_DAYS_FOR_ANALYSIS` guard |
| Constant metric (std = 0) | Anomaly detection skipped for that metric | Zero-std guard in code |
| Multiple simultaneous anomalies | Each flagged independently; no root-cause linking | Future work: correlation between co-occurring anomalies |
| Non-linear trends (plateau, U-shape) | May be missed or produce low R² / abstention | Future work: polynomial or piecewise regression |
| Skewed distributions | Z-score may over/under-flag | Future work: robust z (median + MAD) |
| Missing days (gaps in date index) | Day-number index still increments correctly; gap not noted | Future work: detect and annotate gaps |

---

## Output Schema

`insights.json` contains three top-level keys:

```json
{
  "trend_insights": [...],   // Component 1 + 3
  "anomalies":      [...],   // Component 2
  "abstentions":    [...]    // Component 4
}
```

Each array element has a `user_id` and `type` field for easy filtering.
