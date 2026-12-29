"""Real-time escalation signal detection on live call transcripts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re

@dataclass(frozen=True)
class EscalationSignal:
    category: str
    severity: str  # "high" | "critical"
    reason: str
    speaker: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


_RULES: list[tuple[str, str, str, re.Pattern[str]]] = [
    (
        "manager_requested",
        "critical",
        "Participant explicitly requested a manager or supervisor.",
        re.compile(
            r"\b(speak to|talk to|get me|put on|transfer me to|need)\s+(a\s+|your\s+)?(manager|supervisor|senior|director)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "legal_or_regulatory",
        "critical",
        "Caller mentioned legal, regulatory, or chargeback escalation.",
        re.compile(
            r"\b(lawyer|attorney|sue|lawsuit|regulator|formal complaint|chargeback|ombudsman)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cancellation_threat",
        "high",
        "Caller threatened to cancel or close their account.",
        re.compile(
            r"\b(cancel|close|terminate)\s+(my|our|the)\s+(account|contract|subscription|service)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "high_frustration",
        "high",
        "Elevated frustration or unresolved dispute detected.",
        re.compile(
            r"\b(unacceptable|ridiculous|fed up|this is absurd|nobody is helping|called three times)\b",
            re.IGNORECASE,
        ),
    ),
]


def detect_escalation(speaker: str, text: str) -> EscalationSignal | None:
    """Inspect a transcript utterance and return an EscalationSignal if triggered."""
    cleaned = text.strip()
    if not cleaned:
        return None
    for category, severity, reason, pattern in _RULES:
        if pattern.search(cleaned):
            return EscalationSignal(
                category=category,
                severity=severity,
                reason=reason,
                speaker=speaker,
            )
    return None
