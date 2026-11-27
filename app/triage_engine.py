"""
GramArogya AI - Offline-First Clinical Triage Engine
=====================================================
A deterministic, rule-based clinical decision-support engine that runs entirely
offline (no network, no API keys). It is the *always-available* safety net that
keeps the product functional even when every AI/translation service is down.

Design principles
-----------------
1. Deterministic: same inputs -> same outputs (auditable, testable).
2. Red-flag first: life-threatening signs short-circuit and escalate to 108.
3. WHO/IMCI inspired scoring: symptom severity weights mapped to a triage tier.
4. Vernacular aware: understands Hindi/Hinglish/English symptom keywords via a
   lightweight synonym lexicon so rural ASHA workers can speak naturally.

This module is intentionally dependency-free so it can be unit-tested and run
anywhere Python runs (including a Raspberry Pi in a village PHC).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Triage tiers (aligned with common triage colour systems)
# ---------------------------------------------------------------------------
TIER_RED = "RED"          # Emergency - refer immediately (call 108)
TIER_ORANGE = "ORANGE"    # Urgent - refer within 24h
TIER_YELLOW = "YELLOW"    # Semi-urgent - treat locally, review
TIER_GREEN = "GREEN"      # Self-care / routine


@dataclass
class TriageResult:
    """Structured triage output returned to the UI and stored in the report."""

    tier: str
    score: int
    max_score: int
    headline: str
    reasoning: List[str] = field(default_factory=list)
    red_flags: List[str] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    matched_symptoms: List[str] = field(default_factory=list)
    differential: List[str] = field(default_factory=list)
    referral_facility: Optional[str] = None
    call_emergency: bool = False
    engine: str = "offline-rules-v1"
    disclaimer: str = (
        "This is a decision-support aid for trained health workers, not a "
        "diagnosis. Always use clinical judgement. Emergencies: call 108."
    )

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Symptom lexicon
# ---------------------------------------------------------------------------
# Each entry: canonical symptom -> (severity weight, [keyword aliases])
# Severity weights are tuned to a 0-40 scale; >=24 escalates to RED.
# ---------------------------------------------------------------------------
SYMPTOM_LEXICON: Dict[str, Dict] = {
    "breathing_difficulty": {
        "weight": 14,
        "aliases": [
            "saans nahi", "saans lene", "breathless", "cannot breathe",
            "can't breathe", "shortness of breath", "saans phulna",
            "dam ghutna", "wheez", "gasping", "choking",
        ],
        "label": "Difficulty breathing",
    },
    "chest_pain": {
        "weight": 12,
        "aliases": [
            "chest pain", "seene mein dard", "chhati dard", "chest tightness",
            "seene me dard", "heart pain", "chest heaviness",
        ],
        "label": "Chest pain",
    },
    "unconscious": {
        "weight": 18,
        "aliases": [
            "unconscious", "behosh", "fainted", "passed out", "not responding",
            "faint ho", "coma", "collapsed",
        ],
        "label": "Loss of consciousness",
    },
    "convulsion": {
        "weight": 16,
        "aliases": [
            "convulsion", "seizure", "fits", "mirgi", "jhhatke", "fainting fits",
            "shaking body",
        ],
        "label": "Convulsions / fits",
    },
    "severe_bleeding": {
        "weight": 15,
        "aliases": [
            "heavy bleeding", "khoon bahut", "bleeding a lot", "blood loss",
            "khoon ruk nahi", "uncontrolled bleeding", "haemorrhage",
        ],
        "label": "Severe bleeding",
    },
    "high_fever": {
        "weight": 8,
        "aliases": [
            "high fever", "tez bukhar", "104 fever", "103 fever",
            "very hot body", "bukhar zyada", "burning up",
        ],
        "label": "High fever",
    },
    "fever": {
        "weight": 4,
        "aliases": ["fever", "bukhar", "temperature", "jwar", "hot body"],
        "label": "Fever",
    },
    "dehydration": {
        "weight": 7,
        "aliases": [
            "no urine", "peshab nahi", "sunken eyes", "skin pinch",
            "very thirsty", "dehydrated", "dry mouth", "weakness after diarrhea",
        ],
        "label": "Signs of dehydration",
    },
    "diarrhea": {
        "weight": 5,
        "aliases": ["diarrhea", "diarrhoea", "loose motion", "dast", "dast lag",
                    "watery stool", "repeated stool"],
        "label": "Diarrhoea",
    },
    "vomiting": {
        "weight": 4,
        "aliases": ["vomiting", "ulti", "vomit", "throwing up", "nausea",
                    "ulti ho rahi"],
        "label": "Vomiting",
    },
    "severe_headache": {
        "weight": 6,
        "aliases": [
            "severe headache", "tez sir dard", "worst headache", "head bursting",
            "sir phata", "migraine", "head pain bad",
        ],
        "label": "Severe headache",
    },
    "stiff_neck": {
        "weight": 9,
        "aliases": ["stiff neck", "gardan akad", "neck stiffness",
                    "cannot bend neck", "neck pain fever"],
        "label": "Stiff neck",
    },
    "bleeding_pregnancy": {
        "weight": 17,
        "aliases": [
            "pregnant bleeding", "garbhwati khoon", "bleeding in pregnancy",
            "labour pain early", "water broke", "preterm",
        ],
        "label": "Bleeding in pregnancy",
    },
    "swelling_face": {
        "weight": 8,
        "aliases": ["face swelling", "chehra sujan", "puffy face", "swollen face",
                    "swelling face and feet"],
        "label": "Facial / body swelling",
    },
    "cough": {
        "weight": 3,
        "aliases": ["cough", "khansi", "dry cough", "coughing", "khaansi"],
        "label": "Cough",
    },
    "cough_blood": {
        "weight": 11,
       aliases: [],
        "label": "Coughing blood",
    },
}