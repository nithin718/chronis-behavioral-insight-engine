# Chronis Behavioral Insight Engine

**Task A — Behavioral Insight Engine**

Analyzes 30-day daily behavioral logs and produces explainable, evidence-backed
insights with confidence scores. Implements all four required components:
pattern discovery, anomaly detection, insight generation, and evidence-based
abstention.

---

## Quick Start

```bash
git clone <your-repo-url>
cd chronis
pip install -r requirements.txt
python3 insight_engine.py        # run engine on data.csv
pytest test_engine.py -v         # run 21-test suite
```

Or with the shell script:
```bash
chmod +x run.sh && ./run.sh
```

---

## Architecture

```
insight_engine.py
├── load_data()                  # CSV → DataFrame
├── analyze_user(user_id)
│   ├── _print_summary()         # descriptive stats
│   ├── _generate_trend_insights()   # Component 1 + 3 + 4
│   ├── _detect_anomalies()      # Component 2
│   └── _print_suggestions()
└── run_all_users()              # → insights.json
```

### Component 1 — Pattern Discovery
Linear regression (`scipy.stats.linregress`) on day-number vs metric value.
A trend is flagged only when |slope / mean| ≥ 0.4 %/day.

### Component 2 — Anomaly Detection
Per-metric z-score: `z = (value − mean) / std`. Days with |z| ≥ 2.0 are
flagged as anomalies. Each anomaly record includes the value, z-score,
population mean/std, and a ±3 day local context average.

### Component 3 — Insight Generation
Every insight includes a plain-English sentence, a confidence score in
[0.30, 0.90], and an evidence string (first-half vs second-half averages,
slope %/day, R², p-value).

Confidence formula:
```
confidence = 0.30 + R² × 0.45 + max(0, 1 − p_value × 10) × 0.15
```

### Component 4 — Abstention
When R² < 0.10, the system records an abstention instead of publishing an
insight. The abstention log records the metric, reason, R², and p-value so
analysts know the data was inspected, not ignored.

---

## Sample Output

### Console (U3 excerpt)

```
============================================================
  Analysis for U3  (30 days)
============================================================
  Daily steps            avg=7803.4  std=2313.4  min=4104  max=11900
  Sleep hours            avg=6.9  std=0.9  min=6  max=8
  ...

🔍 Trend Insights:
  ⬜ Daily steps: insufficient evidence to identify a trend (R²=0.020 < 0.1).
     Data too noisy to draw a conclusion.

  📈 Insight:    Sleep hours has been increasing over the period.
     Confidence: 0.49
     Evidence:   Average moved from 6.6 to 7.2 (increasing 0.6%/day).
                 R²=0.172, p=0.0228.

  📉 Insight:    Deep work hours has been decreasing over the period.
     Confidence: 0.49
     Evidence:   Average moved from 3.7 to 2.4 (decreasing 2.5%/day).
                 R²=0.168, p=0.0246.

🚨 Anomalies:
  No anomalies detected (|z| < 2.0 for all metrics).

💡 Suggestions:
  📌 Deep work is declining. Block a fixed 2-hour focus window
     every morning before checking messages.
```

### insights.json (excerpt)

```json
{
  "trend_insights": [
    {
      "user_id": "U3",
      "type": "trend",
      "metric": "sleep_hours",
      "insight": "Sleep hours has been increasing over the period.",
      "direction": "increasing",
      "confidence": 0.49,
      "evidence": "Average moved from 6.6 to 7.2 (increasing 0.6%/day). R²=0.172, p=0.0228.",
      "slope_per_day": 0.0425,
      "r2": 0.1718,
      "p_value": 0.0228
    }
  ],
  "anomalies": [],
  "abstentions": [
    {
      "user_id": "U1",
      "metric": "steps",
      "reason": "R²=0.036 below threshold 0.1",
      "r2": 0.0362,
      "p_value": 0.3138
    }
  ]
}
```

---

## Test Suite

```
pytest test_engine.py -v

21 tests across 5 classes:
  TestPatternDiscovery   (5 tests) — trend detection + confidence bounds
  TestAnomalyDetection   (6 tests) — spike, crash, false-positive rate, schema
  TestInsightGeneration  (3 tests) — readability, evidence, multi-user isolation
  TestAbstention         (5 tests) — noise → abstain, trend → no abstain, schema
  TestOutputFormat       (2 tests) — JSON created + valid on real data
```

---

## Configurable Thresholds

All thresholds are module-level constants in `insight_engine.py`:

| Constant | Default | Effect |
|---|---|---|
| `MIN_R2_FOR_INSIGHT` | 0.10 | Below this → abstain |
| `MIN_SLOPE_PCT_PER_DAY` | 0.4 | Smaller slope → "stable" |
| `ANOMALY_Z_THRESHOLD` | 2.0 | Smaller → more sensitive |
| `MIN_DAYS_FOR_ANALYSIS` | 7 | Fewer rows → refuse analysis |

---

## Output Files

| File | Contents |
|---|---|
| `insights.json` | All trend insights, anomalies, and abstentions |
| `{user_id}_trends.png` | Per-user 5-panel chart with trend lines + anomaly markers |

---

## Limitations

See `decisions.md` for full methodology, assumption list, and failure mode table.
Key limitations: linear-only trends, no seasonality detection, z-score assumes
approximate normality, 30-day window only.
