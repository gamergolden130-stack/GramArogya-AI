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
        "aliases": ["coughing blood", "khoon wali khansi", "blood in sputum",
                    "tb", "tuberculosis signs", "khoon thook"],
        "label": "Coughing blood",
    },
    "rash": {
        "weight": 3,
        "aliases": ["rash", "daane", "skin spots", "itching", "kharish",
                    "red spots", "skin eruption"],
        "label": "Skin rash",
    },
    "abdominal_pain": {
        "weight": 5,
        "aliases": [
            "abdominal pain", "pet dard", "stomach ache", "belly pain",
            "tummy pain", "pet me dard",
        ],
        "label": "Abdominal pain",
    },
    "joint_pain": {
        "weight": 2,
        "aliases": ["joint pain", "jodo mein dard", "knee pain", "body ache",
                    "gathiya", "joint swelling"],
        "label": "Joint / body pain",
    },
    "weight_loss": {
        "weight": 5,
        "aliases": ["weight loss", "wajan kam", "losing weight", "thin",
                    "loss of appetite long", "bhookh nahi"],
        "label": "Unexplained weight loss",
    },
    "confusion": {
        "weight": 10,
        "aliases": ["confused", "behosh jaisa", "not making sense", "disoriented",
                    "bakwas kar raha", "drowsy", "unresponsive talking"],
        "label": "Confusion / altered mental state",
    },
}

# Absolute red-flag symptoms: presence alone triggers immediate RED escalation.
HARD_RED_FLAGS = {
    "unconscious",
    "convulsion",
    "severe_bleeding",
    "bleeding_pregnancy",
    "cough_blood",
    "chest_pain",
}

# Age/context based high-risk modifiers
HIGH_RISK_CONTEXTS = {
    "pregnancy": "Pregnancy reported",
    "newborn": "Newborn / infant under 2 months",
    "elderly": "Elderly patient (65+)",
    "infant": "Infant under 5 years",
}


def _normalise(text: str) -> str:
    """Lowercase and collapse whitespace for robust matching."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _detect_symptoms(text: str) -> Dict[str, Dict]:
    """Return {'canonical': {'label', 'weight', 'matched_alias'}} for matches."""
    norm = _normalise(text)
    found: Dict[str, Dict] = {}
    for key, spec in SYMPTOM_LEXICON.items():
        for alias in spec["aliases"]:
            if alias in norm:
                found[key] = {
                    "label": spec["label"],
                    "weight": spec["weight"],
                    "matched_alias": alias,
                }
                break
    return found


def _detect_contexts(text: str, age: Optional[int]) -> List[str]:
    """Detect high-risk demographic contexts from free text and age."""
    norm = _normalise(text)
    ctx: List[str] = []
    if any(w in norm for w in ("pregnant", "garbh", "pregnancy", "aorat pregnant")):
        ctx.append("pregnancy")
    if age is not None:
        if age < 0.25:
            ctx.append("newborn")
        elif age < 5:
            ctx.append("infant")
        elif age >= 65:
            ctx.append("elderly")
    return ctx


def _score_to_tier(score: int, has_hard_flag: bool) -> str:
    if has_hard_flag or score >= 24:
        return TIER_RED
    if score >= 14:
        return TIER_ORANGE
    if score >= 6:
        return TIER_YELLOW
    return TIER_GREEN


def _differential(found: Dict[str, Dict]) -> List[str]:
    """Produce a short, plausible differential list (not a diagnosis)."""
    keys = set(found.keys())
    diff: List[str] = []
    if {"fever", "stiff_neck", "severe_headache"} <= keys or \
       {"high_fever", "stiff_neck"} <= keys:
        diff.append("Possible meningitis - urgent referral")
    if {"high_fever", "cough", "breathing_difficulty"} & keys and \
       "breathing_difficulty" in keys:
        diff.append("Possible pneumonia - assess for fast breathing")
    if {"diarrhea", "dehydration"} <= keys:
        diff.append("Acute diarrhoea with dehydration - ORS + zinc")
    if {"cough", "weight_loss", "cough_blood"} & keys:
        diff.append("TB screening indicated (cough > 2 weeks)")
    if {"fever", "rash"} <= keys:
        diff.append("Febrile illness with rash - rule out dengue/measles")
    if {"chest_pain", "breathing_difficulty"} & keys:
        diff.append("Cardio-pulmonary emergency - do not delay")
    if {"bleeding_pregnancy"} & keys:
        diff.append("Obstetric emergency - refer to FRU immediately")
    if not diff:
        diff.append("Non-specific symptoms - symptomatic care & review")
    return diff


def _actions_for_tier(tier: str, found: Dict[str, Dict]) -> List[str]:
    actions: List[str] = []
    if tier == TIER_RED:
        actions.extend([
            "Stabilise patient and start basic life support if trained.",
            "Call 108 ambulance / refer to nearest FRU NOW.",
            "Do not leave the patient unattended.",
        ])
    elif tier == TIER_ORANGE:
        actions.extend([
            "Refer to PHC/CHC within 24 hours.",
            "Give first-line symptomatic treatment per protocol.",
            "Arrange transport and follow up within a day.",
        ])
    elif tier == TIER_YELLOW:
        actions.extend([
            "Manage locally with symptomatic treatment.",
            "Advise return if symptoms worsen.",
            "Document vitals and review in 48-72 hours.",
        ])
    else:
        actions.extend([
            "Provide home-care advice and counselling.",
            "Advise ORS/fluids and rest as needed.",
            "Return if new warning signs appear.",
        ])

    # Targeted protocol hints
    if "diarrhea" in found or "dehydration" in found:
        actions.append("Give ORS after each loose stool and zinc for 14 days (child).")
    if "high_fever" in found:
        actions.append("Assess for malaria/dengue in endemic area; antipyretic per weight.")
    if "breathing_difficulty" in found:
        actions.append("Count respiratory rate; give oxygen if available.")
    if "pregnancy" in found.get("__ctx__", {}):
        pass
    return actions


def triage(
    complaint: str,
    age: Optional[int] = None,
    sex: Optional[str] = None,
    vitals: Optional[Dict] = None,
) -> TriageResult:
    """
    Run offline clinical triage on a free-text complaint.

    Args:
        complaint: free-text symptoms (any of en/hi/hinglish).
        age: patient age in years (optional).
        sex: 'M'/'F'/'O' (optional).
        vitals: optional dict e.g. {'temp': 39.5, 'spo2': 88, 'hr': 130}.

    Returns:
        TriageResult with tier, score, reasoning, actions.
    """
    started = time.time()
    found = _detect_symptoms(complaint)
    contexts = _detect_contexts(complaint, age)

    reasoning: List[str] = []
    red_flags: List[str] = []

    score = 0
    for key, info in found.items():
        score += info["weight"]
        reasoning.append(
            f"'{info['label']}' detected (weight {info['weight']})"
        )

    has_hard_flag = any(k in HARD_RED_FLAGS for k in found.keys())
    for k in found:
        if k in HARD_RED_FLAGS:
            red_flags.append(found[k]["label"])

    # Context modifiers add risk
    for ctx in contexts:
        score += 4
        reasoning.append(f"High-risk context: {HIGH_RISK_CONTEXTS[ctx]} (+4)")

    # Vitals-based escalation (deterministic overrides)
    vitals = vitals or {}
    try:
        if vitals.get("spo2") is not None and float(vitals["spo2"]) < 92:
            score += 12
            red_flags.append(f"Low SpO2 {vitals['spo2']}%")
            reasoning.append("SpO2 below 92% (+12)")
        if vitals.get("temp") is not None and float(vitals["temp"]) >= 103:
            score += 6
            reasoning.append("Very high temperature >=103F (+6)")
        if vitals.get("hr") is not None and float(vitals["hr"]) > 120:
            score += 6
            reasoning.append("Tachycardia HR>120 (+6)")
    except (ValueError, TypeError):
        pass

    tier = _score_to_tier(score, has_hard_flag)
    max_score = 40

    headlines = {
        TIER_RED: "EMERGENCY - refer immediately",
        TIER_ORANGE: "URGENT - refer within 24 hours",
        TIER_YELLOW: "SEMI-URGENT - manage & review",
        TIER_GREEN: "ROUTINE - home care",
    }

    actions = _actions_for_tier(tier, found)

    facility = None
    if tier in (TIER_RED, TIER_ORANGE):
        facility = "Nearest First Referral Unit (FRU) / District Hospital"

    return TriageResult(
        tier=tier,
        score=min(score, max_score),
        max_score=max_score,
        headline=headlines[tier],
        reasoning=reasoning,
        red_flags=red_flags,
        recommended_actions=actions,
        matched_symptoms=[i["label"] for i in found.values()],
        differential=_differential(found),
        referral_facility=facility,
        call_emergency=(tier == TIER_RED),
        engine=f"offline-rules-v1 ({int((time.time()-started)*1000)}ms)",
    )


# ---------------------------------------------------------------------------
# Self-test (run: python -m app.triage_engine)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cases = [
        ("bukhar aur khansi 3 din se", 30, None, {}),
        ("tez bukhar, gardan akad, behosh", 22, "M", {"temp": 103.5}),
        ("dast aur ulti, peshab nahi", 2, "F", {}),
        ("seene mein dard aur saans nahi aa rahi", 58, "M", {"spo2": 88}),
        ("halka sir dard", 25, "F", {}),
    ]
    for c in cases:
        r = triage(c[0], age=c[1], vitals=c[3])
        print(f"\n>> {c[0]!r}")
        print(f"   TIER={r.tier} SCORE={r.score}/{r.max_score} FLAGS={r.red_flags}")
        print(f"   {r.headline}")
