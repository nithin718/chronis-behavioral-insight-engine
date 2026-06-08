"""
test_engine.py — Test suite for Chronis Behavioral Insight Engine

Covers:
  - Component 1: Pattern discovery (trend detection)
  - Component 2: Anomaly detection
  - Component 3: Insight generation (format + confidence bounds)
  - Component 4: Abstention when evidence is insufficient

Run with:  pytest test_engine.py -v
"""

import pytest
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime, timedelta

from insight_engine import BehavioralInsightEngine, MIN_R2_FOR_INSIGHT, ANOMALY_Z_THRESHOLD


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_df(steps=None, sleep=None, deep_work=None, exercise=None, screen=None,
            n=30, user_id="TEST"):
    """Build a synthetic DataFrame with controllable per-metric values."""
    dates = [datetime(2026, 1, 1) + timedelta(days=i) for i in range(n)]
    rng = np.random.default_rng(seed=42)

    def fill(v):
        if v is None:
            return rng.uniform(5000, 10000, n)
        if isinstance(v, (int, float)):
            return np.full(n, float(v))
        return np.array(v, dtype=float)

    return pd.DataFrame({
        "user_id":           [user_id] * n,
        "date":              pd.to_datetime(dates),
        "steps":             fill(steps),
        "sleep_hours":       fill(sleep) if sleep is not None else rng.uniform(6, 9, n),
        "deep_work_hours":   fill(deep_work) if deep_work is not None else rng.uniform(2, 6, n),
        "exercise_minutes":  fill(exercise) if exercise is not None else rng.uniform(10, 90, n),
        "screen_time_hours": fill(screen) if screen is not None else rng.uniform(2, 9, n),
    })


def engine_with(df):
    """Return an engine loaded with the given DataFrame."""
    eng = BehavioralInsightEngine()
    eng.data = df
    return eng


# ── Component 1: Pattern Discovery ────────────────────────────────────────────

class TestPatternDiscovery:

    def test_detects_strong_upward_trend(self):
        """A clearly increasing metric should produce a trend insight."""
        n = 30
        steps = np.linspace(4000, 12000, n)   # clean upward line
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        step_insights = [i for i in eng.insights
                         if i["metric"] == "steps" and i["direction"] == "increasing"]
        assert len(step_insights) >= 1, "Expected increasing-steps insight"

    def test_detects_strong_downward_trend(self):
        """A clearly decreasing metric should produce a declining trend insight."""
        n = 30
        steps = np.linspace(12000, 3000, n)
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        step_insights = [i for i in eng.insights
                         if i["metric"] == "steps" and i["direction"] == "decreasing"]
        assert len(step_insights) >= 1, "Expected decreasing-steps insight"

    def test_stable_metric_produces_no_insight(self):
        """A perfectly flat metric should not generate a trend insight."""
        df  = make_df(steps=8000)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        step_insights = [i for i in eng.insights if i["metric"] == "steps"]
        assert len(step_insights) == 0, "Flat metric should produce no insight"

    def test_insight_confidence_within_bounds(self):
        """All confidence scores must lie in [0.0, 1.0]."""
        n = 30
        steps = np.linspace(4000, 12000, n)
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        for record in eng.insights:
            assert 0.0 <= record["confidence"] <= 1.0, (
                f"Confidence out of bounds: {record['confidence']}"
            )

    def test_insight_has_required_fields(self):
        """Every insight record must contain the required schema fields."""
        n = 30
        steps = np.linspace(4000, 12000, n)
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        required = {"user_id", "type", "metric", "insight", "confidence", "evidence",
                    "direction", "slope_per_day", "r2", "p_value"}
        for record in eng.insights:
            missing = required - set(record.keys())
            assert not missing, f"Insight missing fields: {missing}"


# ── Component 2: Anomaly Detection ────────────────────────────────────────────

class TestAnomalyDetection:

    def test_detects_spike(self):
        """A single extreme spike should be flagged as an anomaly."""
        steps = np.full(30, 7000.0)
        steps[14] = 25000   # >2σ spike
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        step_anomalies = [a for a in eng.anomalies if a["metric"] == "steps"]
        assert len(step_anomalies) >= 1, "Expected anomaly for spike day"

    def test_detects_crash(self):
        """A single extreme drop should be flagged as an anomaly."""
        steps = np.full(30, 9000.0)
        steps[7] = 500      # very low day
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        step_anomalies = [a for a in eng.anomalies if a["metric"] == "steps"]
        assert len(step_anomalies) >= 1, "Expected anomaly for crash day"

    def test_no_anomaly_for_normal_variance(self):
        """Normally distributed data should produce zero or very few anomalies."""
        rng   = np.random.default_rng(seed=0)
        steps = rng.normal(8000, 500, 30)    # tight distribution
        df    = make_df(steps=steps)
        eng   = engine_with(df)
        eng.analyze_user("TEST")
        step_anomalies = [a for a in eng.anomalies if a["metric"] == "steps"]
        # With σ=500 and threshold=2σ, we expect 0–1 flagged in 30 samples
        assert len(step_anomalies) <= 1, (
            f"Too many false-positive anomalies: {len(step_anomalies)}"
        )

    def test_anomaly_record_has_required_fields(self):
        """Every anomaly record must contain the required schema fields."""
        steps = np.full(30, 7000.0)
        steps[14] = 25000
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        required = {"user_id", "type", "metric", "date", "value",
                    "z_score", "mean", "std", "direction", "explanation"}
        for record in eng.anomalies:
            missing = required - set(record.keys())
            assert not missing, f"Anomaly missing fields: {missing}"

    def test_anomaly_z_score_exceeds_threshold(self):
        """All reported anomalies must have |z| >= ANOMALY_Z_THRESHOLD."""
        steps = np.full(30, 7000.0)
        steps[14] = 25000
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        for a in eng.anomalies:
            assert abs(a["z_score"]) >= ANOMALY_Z_THRESHOLD, (
                f"Anomaly z={a['z_score']} is below threshold {ANOMALY_Z_THRESHOLD}"
            )

    def test_anomaly_direction_label(self):
        """Spike direction label should be 'unusually high'."""
        steps = np.full(30, 7000.0)
        steps[14] = 25000
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        spike = [a for a in eng.anomalies
                 if a["metric"] == "steps" and a["value"] > 20000]
        assert spike[0]["direction"] == "unusually high"


# ── Component 3: Insight Generation ───────────────────────────────────────────

class TestInsightGeneration:

    def test_insight_text_is_human_readable(self):
        """Insight text must be a non-empty plain-English sentence."""
        steps = np.linspace(4000, 12000, 30)
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        for record in eng.insights:
            assert isinstance(record["insight"], str)
            assert len(record["insight"]) > 10, "Insight text too short"

    def test_evidence_string_is_non_empty(self):
        steps = np.linspace(4000, 12000, 30)
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        for record in eng.insights:
            assert isinstance(record["evidence"], str)
            assert len(record["evidence"]) > 10, "Evidence string too short"

    def test_multiple_users_tracked_separately(self):
        """Insights for different users must not be mixed up."""
        df_u1 = make_df(steps=np.linspace(4000, 12000, 30), user_id="U1")
        df_u2 = make_df(steps=np.linspace(12000, 4000, 30), user_id="U2")
        combined = pd.concat([df_u1, df_u2], ignore_index=True)

        eng = BehavioralInsightEngine()
        eng.data = combined
        eng.analyze_user("U1")
        eng.analyze_user("U2")

        u1_insights = [i for i in eng.insights if i["user_id"] == "U1"]
        u2_insights = [i for i in eng.insights if i["user_id"] == "U2"]
        # U1 steps increasing, U2 steps decreasing — directions must differ
        u1_dirs = {i["direction"] for i in u1_insights if i["metric"] == "steps"}
        u2_dirs = {i["direction"] for i in u2_insights if i["metric"] == "steps"}
        assert u1_dirs != u2_dirs, "U1 and U2 step trends should differ"


# ── Component 4: Evidence Sufficiency / Abstention ────────────────────────────

class TestAbstention:

    def test_abstains_on_pure_noise(self):
        """Pure white noise should trigger abstention (R² ≈ 0)."""
        rng   = np.random.default_rng(seed=99)
        steps = rng.uniform(3000, 12000, 30)   # no trend, high noise
        df    = make_df(steps=steps)
        eng   = engine_with(df)
        eng.analyze_user("TEST")
        step_abstentions = [a for a in eng.abstentions if a["metric"] == "steps"]
        assert len(step_abstentions) >= 1, (
            "Expected abstention for pure-noise steps data"
        )

    def test_no_abstention_for_strong_trend(self):
        """Strong trend data should not be abstained from."""
        steps = np.linspace(3000, 13000, 30)
        df  = make_df(steps=steps)
        eng = engine_with(df)
        eng.analyze_user("TEST")
        step_abstentions = [a for a in eng.abstentions if a["metric"] == "steps"]
        assert len(step_abstentions) == 0, (
            "Should not abstain on a clean linear trend"
        )

    def test_abstention_record_has_required_fields(self):
        """Abstention records must include user_id, metric, reason, r2, p_value."""
        rng   = np.random.default_rng(seed=7)
        steps = rng.uniform(3000, 12000, 30)
        df    = make_df(steps=steps)
        eng   = engine_with(df)
        eng.analyze_user("TEST")
        required = {"user_id", "metric", "reason", "r2", "p_value"}
        for record in eng.abstentions:
            missing = required - set(record.keys())
            assert not missing, f"Abstention missing fields: {missing}"

    def test_abstention_r2_below_threshold(self):
        """Every abstention must record an R² value below the configured threshold."""
        rng   = np.random.default_rng(seed=7)
        steps = rng.uniform(3000, 12000, 30)
        df    = make_df(steps=steps)
        eng   = engine_with(df)
        eng.analyze_user("TEST")
        for record in eng.abstentions:
            assert record["r2"] < MIN_R2_FOR_INSIGHT, (
                f"Abstention R²={record['r2']} should be below {MIN_R2_FOR_INSIGHT}"
            )

    def test_refuses_too_few_rows(self):
        """Fewer than MIN_DAYS_FOR_ANALYSIS rows → analyze_user returns None."""
        df  = make_df(n=5)
        eng = engine_with(df)
        result = eng.analyze_user("TEST")
        assert result is None, "Expected None for insufficient data"


# ── JSON Output ────────────────────────────────────────────────────────────────

class TestOutputFormat:

    def test_run_all_users_creates_insights_json(self, tmp_path, monkeypatch):
        """run_all_users should write a valid insights.json."""
        monkeypatch.chdir(tmp_path)
        df_u1 = make_df(steps=np.linspace(4000, 12000, 30), user_id="U1")
        df_u2 = make_df(steps=np.linspace(12000, 4000, 30), user_id="U2")
        combined = pd.concat([df_u1, df_u2], ignore_index=True)

        eng = BehavioralInsightEngine()
        eng.data = combined
        eng.run_all_users()

        path = tmp_path / "insights.json"
        assert path.exists(), "insights.json not created"
        with open(path) as f:
            data = json.load(f)
        assert "trend_insights" in data
        assert "anomalies"      in data
        assert "abstentions"    in data

    def test_json_is_valid_on_real_data(self, tmp_path, monkeypatch):
        """Running on data.csv (if present) produces valid JSON."""
        real_csv = os.path.join(os.path.dirname(__file__), "data.csv")
        if not os.path.exists(real_csv):
            pytest.skip("data.csv not found — skipping real-data test")

        monkeypatch.chdir(tmp_path)
        eng = BehavioralInsightEngine()
        eng.load_data(real_csv)
        eng.run_all_users()

        path = tmp_path / "insights.json"
        with open(path) as f:
            data = json.load(f)
        assert isinstance(data["trend_insights"], list)
        assert isinstance(data["anomalies"],      list)
        assert isinstance(data["abstentions"],    list)
