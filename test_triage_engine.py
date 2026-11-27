"""
GramArogya AI - Unit Tests
Deterministic behaviour + edge cases for the offline triage engine.
Run from the project root:  python -m pytest tests -v
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.triage_engine import triage  # noqa: E402


def test_red_flag_emergency():
    """A hard red-flag symptom forces RED regardless of score."""
    r = triage("unconscious", age=30, vitals={})
    assert r.tier == "RED"
    assert r.call_emergency is True
    assert "Loss of consciousness" in r.red_flags


def test_breathing_difficulty_high_score():
    """Breathing difficulty should escalate to a high tier."""
    r = triage("breathless and cannot breathe", age=45, vitals={})
    assert r.tier in ("RED", "ORANGE")
    assert "Difficulty breathing" in r.matched_symptoms


def test_low_spo2_escalates_to_red():
    """Low SpO2 (<92%) is a deterministic red escalation."""
    r = triage("cough", age=50, vitals={"spo2": 85})
    assert r.tier == "RED"


def test_normal_symptoms_green_tier():
    """Mild isolated symptoms return GREEN."""
    r = triage("halka sir dard", age=25, vitals={})
    assert r.tier == "GREEN"
    assert r.score < 6


def test_chest_pain_is_hard_red():
    """Chest pain is a hard red flag -> RED."""
    r = triage("fever and chest pain", age=35, vitals={})
    assert r.tier == "RED"
    assert any("Chest pain" in f for f in r.red_flags)


def test_diarrhoea_dehydration_advice():
    """Diarrhoea + dehydration should surface ORS/zinc guidance."""
    r = triage("dast aur ulti, peshab nahi", age=2, vitals={})
    joined = " ".join(r.recommended_actions).lower()
    assert "ors" in joined
    assert r.tier in ("ORANGE", "RED")


def test_differential_returns_plausible_list():
    """Differential should include plausible considerations."""
    r = triage("fever, cough, breathing difficulty", age=40, vitals={})
    joined = " ".join(r.differential)
    assert "pneumonia" in joined.lower()


def test_result_structure_and_disclaimer():
    """Result must expose all fields and a disclaimer."""
    r = triage("test", age=0, vitals={})
    for attr in (
        "tier", "score", "max_score", "headline", "reasoning", "red_flags",
        "recommended_actions", "matched_symptoms", "differential",
        "referral_facility", "call_emergency", "engine", "disclaimer",
    ):
        assert hasattr(r, attr)
    assert r.disclaimer


def test_deterministic():
    """Same input -> identical output (auditable)."""
    a = triage("tez bukhar aur saans nahi aa rahi", age=60, vitals={})
    b = triage("tez bukhar aur saans nahi aa rahi", age=60, vitals={})
    assert a.to_dict()["tier"] == b.to_dict()["tier"]
    assert a.to_dict()["score"] == b.to_dict()["score"]


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
