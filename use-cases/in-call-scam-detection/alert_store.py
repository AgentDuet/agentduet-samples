"""Structured scam alert persistence and cooldown policy.

Persists private scam detections to ``data/scam_alerts.jsonl`` with masked
phone numbers and deterministic validation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_ALERTS_PATH = Path(__file__).resolve().parent / "data" / "scam_alerts.jsonl"
VALID_RISK_LEVELS = frozenset({"low", "medium", "high", "critical"})
WHISPER_RISK_LEVELS = frozenset({"high", "critical"})


def mask_phone(value: str | None) -> str:
    """Mask a phone number or address so logs never store full PII."""
    if not value:
        return "unknown"
    text = str(value).strip()
    if len(text) <= 4:
        return "****"
    return f"***-{text[-4:]}"


@dataclass(frozen=True)
class ScamAlertRecord:
    timestamp: str
    call_id: str
    caller: str
    executive: str
    risk_level: str
    scam_type: str
    confidence: float
    indicators: list[str] = field(default_factory=list)
    evidence_summary: str = ""
    alert_message: str = ""
    whisper_delivered: bool = False
    suppressed_reason: str | None = None

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def normalize_alert_args(args: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize raw tool arguments from Gemini Live."""
    raw_level = str(args.get("risk_level", "high")).strip().lower()
    risk_level = raw_level if raw_level in VALID_RISK_LEVELS else "high"

    scam_type = str(args.get("scam_type") or "other").strip().lower() or "other"

    try:
        confidence = float(args.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, round(confidence, 3)))

    raw_indicators = args.get("indicators") or []
    if isinstance(raw_indicators, str):
        indicators = [raw_indicators.strip()] if raw_indicators.strip() else []
    elif isinstance(raw_indicators, list):
        indicators = [str(item).strip() for item in raw_indicators if str(item).strip()]
    else:
        indicators = []

    evidence_summary = str(args.get("evidence_summary", "")).strip()
    alert_message = str(args.get("alert_message", "")).strip()
    if not alert_message:
        alert_message = (
            f"Scam alert: possible {scam_type.replace('_', ' ')} detected. "
            "Do not share passcodes or approve transfers."
        )

    return {
        "risk_level": risk_level,
        "scam_type": scam_type,
        "confidence": confidence,
        "indicators": indicators,
        "evidence_summary": evidence_summary,
        "alert_message": alert_message,
    }


class ScamAlertStore:
    """Appends JSONL alert records and enforces whisper threshold + cooldown."""

    def __init__(
        self,
        path: Path = DEFAULT_ALERTS_PATH,
        *,
        min_confidence: float = 0.65,
        cooldown_seconds: float = 15.0,
    ) -> None:
        self.path = path
        self.min_confidence = min_confidence
        self.cooldown_seconds = cooldown_seconds
        self._last_whisper_at: float | None = None
        self._last_scam_type: str | None = None

    def should_whisper(
        self,
        *,
        risk_level: str,
        scam_type: str,
        confidence: float,
        now: float,
    ) -> tuple[bool, str | None]:
        """Decide whether a reported risk should trigger an active whisper alert."""
        if risk_level not in WHISPER_RISK_LEVELS:
            return False, f"risk_level_{risk_level}_below_threshold"
        if confidence < self.min_confidence:
            return False, f"confidence_{confidence:.2f}_below_{self.min_confidence:.2f}"
        if self._last_whisper_at is not None:
            elapsed = now - self._last_whisper_at
            if elapsed < self.cooldown_seconds:
                if risk_level != "critical" or scam_type == self._last_scam_type:
                    return False, "cooldown_active"
        return True, None

    def mark_whisper_delivered(self, *, scam_type: str, now: float) -> None:
        self._last_whisper_at = now
        self._last_scam_type = scam_type

    def record(
        self,
        *,
        call_id: str,
        caller: str | None,
        executive: str | None,
        normalized: dict[str, Any],
        whisper_delivered: bool,
        suppressed_reason: str | None = None,
    ) -> ScamAlertRecord:
        entry = ScamAlertRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            call_id=call_id,
            caller=mask_phone(caller),
            executive=mask_phone(executive),
            risk_level=normalized["risk_level"],
            scam_type=normalized["scam_type"],
            confidence=normalized["confidence"],
            indicators=normalized["indicators"],
            evidence_summary=normalized["evidence_summary"],
            alert_message=normalized["alert_message"],
            whisper_delivered=whisper_delivered,
            suppressed_reason=suppressed_reason,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(entry.to_json_line() + "\n")
        return entry
