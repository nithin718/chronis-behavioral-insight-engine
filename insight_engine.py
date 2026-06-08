"""
Chronis Behavioral Insight Engine
Covers all 4 components:
  1. Pattern Discovery     — linear regression trend detection
  2. Anomaly Detection     — z-score per-metric per-user
  3. Insight Generation    — evidence-backed, human-readable + confidence
  4. Evidence Sufficiency  — abstain when R² or sample size is too weak
"""

import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import subprocess
from scipy.stats import linregress

# ── Thresholds ─────────────────────────────────────────────────────────────────
MIN_R2_FOR_INSIGHT     = 0.10   # below this → abstain on trend
MIN_SLOPE_PCT_PER_DAY  = 0.4    # below this → change not meaningful
ANOMALY_Z_THRESHOLD    = 2.0    # |z| >= 2 → flagged as anomaly
MIN_DAYS_FOR_ANALYSIS  = 7      # fewer rows → refuse entirely
# ───────────────────────────────────────────────────────────────────────────────

METRIC_LABELS = {
    "steps":              "Daily steps",
    "sleep_hours":        "Sleep hours",
    "deep_work_hours":    "Deep work hours",
    "exercise_minutes":   "Exercise minutes",
    "screen_time_hours":  "Screen time hours",
}

GOOD_DIRECTION = {          # True = higher is better
    "steps":             True,
    "sleep_hours":       True,
    "deep_work_hours":   True,
    "exercise_minutes":  True,
    "screen_time_hours": False,
}


class BehavioralInsightEngine:

    def __init__(self):
        self.data     = None
        self.insights = []       # pattern insights
        self.anomalies = []      # anomaly records
        self.abstentions = []    # abstention records

    # ── Data Loading ───────────────────────────────────────────────────────────

    def load_data(self, filename="data.csv"):
        self.data = pd.read_csv(filename)
        self.data["date"] = pd.to_datetime(self.data["date"])
        print(f"✅ Loaded {len(self.data)} rows for "
              f"{self.data['user_id'].nunique()} users")

    # ── Per-user entry point ───────────────────────────────────────────────────

    def analyze_user(self, user_id):
        user_data = (
            self.data[self.data["user_id"] == user_id]
            .copy()
            .sort_values("date")
            .reset_index(drop=True)
        )
        user_data["day_number"] = range(len(user_data))

        if len(user_data) < MIN_DAYS_FOR_ANALYSIS:
            print(f"\n⚠️  {user_id}: only {len(user_data)} days — "
                  f"minimum {MIN_DAYS_FOR_ANALYSIS} required. Skipping.")
            return None

        print(f"\n{'='*60}")
        print(f"  Analysis for {user_id}  ({len(user_data)} days)")
        print(f"{'='*60}")
        self._print_summary(user_data)

        print("\n🔍 Trend Insights:")
        self._generate_trend_insights(user_data, user_id)

        print("\n🚨 Anomalies:")
        self._detect_anomalies(user_data, user_id)

        print("\n💡 Suggestions:")
        self._print_suggestions(user_data, user_id)

        self._plot_user_metrics(user_data, user_id)
        return user_data

    # ── Summary stats ──────────────────────────────────────────────────────────

    def _print_summary(self, user_data):
        metrics = list(METRIC_LABELS.keys())
        for col in metrics:
            print(f"  {METRIC_LABELS[col]:<22} avg={user_data[col].mean():.1f}  "
                  f"std={user_data[col].std():.1f}  "
                  f"min={user_data[col].min():.0f}  "
                  f"max={user_data[col].max():.0f}")

    # ── Component 1 + 3 + 4: Pattern Discovery, Insight Generation, Abstention ─

    def _generate_trend_insights(self, user_data, user_id):
        found_any = False
        days = user_data["day_number"].values

        for col in METRIC_LABELS:
            values = user_data[col].values
            slope, intercept, r_value, p_value, _ = linregress(days, values)
            r2    = r_value ** 2
            mean  = values.mean()
            std   = values.std()

            if mean == 0:
                continue

            pct_per_day = slope / mean * 100

            # Component 4 — Abstention
            if r2 < MIN_R2_FOR_INSIGHT:
                msg = (f"  ⬜ {METRIC_LABELS[col]}: insufficient evidence to "
                       f"identify a trend (R²={r2:.3f} < {MIN_R2_FOR_INSIGHT}). "
                       f"Data too noisy to draw a conclusion.")
                print(msg)
                self.abstentions.append({
                    "user_id":  user_id,
                    "metric":   col,
                    "reason":   f"R²={r2:.3f} below threshold {MIN_R2_FOR_INSIGHT}",
                    "r2":       round(r2, 4),
                    "p_value":  round(p_value, 4),
                })
                continue

            if abs(pct_per_day) < MIN_SLOPE_PCT_PER_DAY:
                print(f"  ➖ {METRIC_LABELS[col]}: stable "
                      f"(slope {pct_per_day:+.2f}%/day — below significance threshold).")
                continue

            # Component 1 — Pattern
            direction   = "increasing" if slope > 0 else "decreasing"
            good        = GOOD_DIRECTION[col]
            positive    = (slope > 0 and good) or (slope < 0 and not good)
            icon        = "📈" if positive else "📉"
            label       = METRIC_LABELS[col]

            # Component 3 — Insight + confidence
            # Confidence: combines R² signal strength with p-value significance.
            # Scaled to [0.30, 0.90] so scores remain honest.
            p_factor    = max(0.0, 1.0 - p_value * 10)
            confidence  = round(min(0.90, 0.30 + r2 * 0.45 + p_factor * 0.15), 2)

            first_half  = values[:len(values)//2].mean()
            second_half = values[len(values)//2:].mean()
            evidence    = (f"Average moved from {first_half:.1f} to {second_half:.1f} "
                           f"({direction} {abs(pct_per_day):.1f}%/day). "
                           f"R²={r2:.3f}, p={p_value:.4f}.")

            insight_text = f"{label} has been {direction} over the period."

            print(f"  {icon} Insight:    {insight_text}")
            print(f"     Confidence: {confidence}")
            print(f"     Evidence:   {evidence}\n")

            record = {
                "user_id":    user_id,
                "type":       "trend",
                "metric":     col,
                "insight":    insight_text,
                "direction":  direction,
                "confidence": confidence,
                "evidence":   evidence,
                "slope_per_day": round(float(slope), 4),
                "r2":         round(r2, 4),
                "p_value":    round(float(p_value), 4),
            }
            self.insights.append(record)
            found_any = True

        if not found_any:
            print("  No significant trends detected.")

    # ── Component 2: Anomaly Detection ────────────────────────────────────────

    def _detect_anomalies(self, user_data, user_id):
        found_any = False

        for col in METRIC_LABELS:
            values = user_data[col].values
            mean   = values.mean()
            std    = values.std()

            if std < 1e-9:          # constant signal — no anomalies possible
                continue

            z_scores = (values - mean) / std

            for idx, z in enumerate(z_scores):
                if abs(z) < ANOMALY_Z_THRESHOLD:
                    continue

                row       = user_data.iloc[idx]
                date_str  = row["date"].strftime("%Y-%m-%d")
                actual    = values[idx]
                direction = "unusually high" if z > 0 else "unusually low"
                label     = METRIC_LABELS[col]

                # Neighbour context: compare to surrounding 3 days
                window     = values[max(0, idx-3):idx+4]
                window_avg = np.delete(window, min(idx, len(window)-1)).mean() \
                             if len(window) > 1 else mean

                explanation = (
                    f"On {date_str}, {label} was {actual:.1f} — {direction} "
                    f"(z={z:.2f}, {abs(z):.1f}σ from mean={mean:.1f}). "
                    f"Local 3-day context avg: {window_avg:.1f}."
                )

                print(f"  ⚠️  {explanation}")
                found_any = True

                self.anomalies.append({
                    "user_id":     user_id,
                    "type":        "anomaly",
                    "metric":      col,
                    "date":        date_str,
                    "value":       round(float(actual), 2),
                    "z_score":     round(float(z), 3),
                    "mean":        round(float(mean), 2),
                    "std":         round(float(std), 2),
                    "direction":   direction,
                    "explanation": explanation,
                })

        if not found_any:
            print("  No anomalies detected (|z| < 2.0 for all metrics).")

    # ── Suggestions ───────────────────────────────────────────────────────────

    def _print_suggestions(self, user_data, user_id):
        days = range(len(user_data))

        slopes = {
            col: linregress(days, user_data[col].values).slope
            for col in METRIC_LABELS
        }

        suggestions = []

        if slopes["steps"] < -30 or slopes["exercise_minutes"] < -2:
            suggestions.append(
                "Physical activity is trending down. "
                "Set a daily floor: 7 000 steps + 30 min exercise. Avoid zero days."
            )
        if slopes["sleep_hours"] < -0.03:
            suggestions.append(
                "Sleep is declining. Protect a consistent bedtime — "
                "even 30 min earlier makes a measurable difference."
            )
        if slopes["screen_time_hours"] > 0.05:
            suggestions.append(
                "Screen time is creeping up. "
                "Try a hard stop 1 h before bed and enforce app limits."
            )
        if slopes["deep_work_hours"] < -0.05:
            suggestions.append(
                "Deep work is declining. "
                "Block a fixed 2-hour focus window every morning before checking messages."
            )
        if not suggestions:
            suggestions.append(
                "Metrics are broadly stable. "
                "Focus on reducing day-to-day variance rather than chasing bigger numbers."
            )

        # Flag if any anomalies exist for this user
        user_anomalies = [a for a in self.anomalies if a["user_id"] == user_id]
        if user_anomalies:
            anomaly_dates = sorted({a["date"] for a in user_anomalies})
            suggestions.append(
                f"Investigate the anomalous days ({', '.join(anomaly_dates[:3])}"
                f"{'…' if len(anomaly_dates) > 3 else ''}) — "
                "disruptions on those days may explain nearby dips."
            )

        for s in suggestions:
            print(f"  📌 {s}")

    # ── Plotting ───────────────────────────────────────────────────────────────

    def _plot_user_metrics(self, user_data, user_id):
        metrics = list(METRIC_LABELS.keys())
        fig, axes = plt.subplots(3, 2, figsize=(14, 11))
        fig.suptitle(f"Behavioral Trends — {user_id}", fontsize=16, fontweight="bold")
        axes = axes.flatten()

        # Collect anomaly dates for this user
        anomaly_dates = {}
        for a in self.anomalies:
            if a["user_id"] == user_id:
                dt = pd.to_datetime(a["date"])
                anomaly_dates.setdefault(a["metric"], []).append(dt)

        for i, col in enumerate(metrics):
            ax = axes[i]
            ax.plot(user_data["date"], user_data[col],
                    marker="o", linestyle="-", color="#378ADD", alpha=0.7,
                    markersize=4, label="Daily value")

            # Trend line
            z = np.polyfit(user_data["day_number"], user_data[col], 1)
            p = np.poly1d(z)
            ax.plot(user_data["date"], p(user_data["day_number"]),
                    "r--", linewidth=2, label="Trend")

            # Mark anomalies
            if col in anomaly_dates:
                for dt in anomaly_dates[col]:
                    row = user_data[user_data["date"] == dt]
                    if not row.empty:
                        ax.scatter(row["date"], row[col],
                                   color="orange", s=80, zorder=5,
                                   label="Anomaly")

            ax.set_title(METRIC_LABELS[col], fontsize=11)
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel("Value", fontsize=9)
            ax.grid(True, alpha=0.3)
            # Deduplicate legend entries
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), fontsize=8)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, fontsize=8)

        axes[-1].set_visible(False)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        filename = f"{user_id}_trends.png"
        plt.savefig(filename, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"\n📊 Chart saved: {filename}")

    # ── Run all users ──────────────────────────────────────────────────────────

    def run_all_users(self):
        for user in sorted(self.data["user_id"].unique()):
            self.analyze_user(user)

        output = {
            "trend_insights": self.insights,
            "anomalies":      self.anomalies,
            "abstentions":    self.abstentions,
        }
        with open("insights.json", "w") as f:
            json.dump(output, f, indent=2)

        print(f"\n{'='*60}")
        print(f"✅  Complete.")
        print(f"   Trend insights : {len(self.insights)}")
        print(f"   Anomalies      : {len(self.anomalies)}")
        print(f"   Abstentions    : {len(self.abstentions)}")
        print(f"   Output file    : insights.json")


if __name__ == "__main__":
    engine = BehavioralInsightEngine()
    engine.load_data()
    engine.run_all_users()
