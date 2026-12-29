"""Structured handoff context records and JSONL audit persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

DEFAULT_HANDOFFS_PATH = Path(__file__).resolve().parent / "data" / "handoffs.jsonl"
VALID_URGENCIES = frozenset({"normal", "high", "urgent"})


def mask_phone(value: str | None) -> str:
    """Mask phone numbers so persisted handoff logs never store raw PII."""
    if not value:
        return "unknown"
    text = str(value).strip()
    if len(text) <= 4:
        return "****"
    return f"***-{text[-4:]}"


@dataclass(frozen=True)
class HandoffRecord:
    timestamp: str
    call_id: str
    caller: str
    human_agent: str
    caller_name: str
    account_ref: str
    reason: str
    urgency: str
    issue_summary: str
    attempted_steps: list[str] = field(default_factory=list)
    whisper_briefing: str = ""
    status: str = "handed_off"  # "handed_off" | "human_unavailable" | "connect_failed"
    whisper_delivered: bool = False
    error_code: str | None = None

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def normalize_handoff_args(args: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize handoff tool arguments from Gemini Live."""
    caller_name = str(args.get("caller_name", "")).strip() or "Caller"
    account_ref = str(args.get("account_ref", "")).strip() or "unprovided"
    reason = str(args.get("reason", "requires_human_expertise")).strip() or "requires_human_expertise"

    raw_urgency = str(args.get("urgency", "normal")).strip().lower()
    urgency = raw_urgency if raw_urgency in VALID_URGENCIES else "normal"

    issue_summary = str(args.get("issue_summary", "")).strip() or "Caller needs live human assistance."

    raw_steps = args.get("attempted_steps") or []
    if isinstance(raw_steps, str):
        attempted_steps = [raw_steps.strip()] if raw_steps.strip() else []
    elif isinstance(raw_steps, list):
        attempted_steps = [str(s).strip() for s in raw_steps if str(s).strip()]
    else:
        attempted_steps = []

    whisper_briefing = str(args.get("whisper_briefing", "")).strip()
    if not whisper_briefing:
        whisper_briefing = (
            f"Warm handoff: {caller_name} (ref {account_ref}) needs help with {issue_summary}."
        )

    return {
        "caller_name": caller_name,
        "account_ref": account_ref,
        "reason": reason,
        "urgency": urgency,
        "issue_summary": issue_summary,
        "attempted_steps": attempted_steps,
        "whisper_briefing": whisper_briefing,
    }


class HandoffStore:
    """Appends structured warm-handoff records to data/handoffs.jsonl."""

    def __init__(self, path: Path = DEFAULT_HANDOFFS_PATH) -> None:
        self.path = path

    def record(
        self,
        *,
        call_id: str,
        caller: str | None,
        human_agent: str | None,
        normalized: dict[str, Any],
        status: str,
        whisper_delivered: bool,
        error_code: str | None = None,
    ) -> HandoffRecord:
        entry = HandoffRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            call_id=call_id,
            caller=mask_phone(caller),
            human_agent=mask_phone(human_agent),
            caller_name=normalized["caller_name"],
            account_ref=normalized["account_ref"],
            reason=normalized["reason"],
            urgency=normalized["urgency"],
            issue_summary=normalized["issue_summary"],
            attempted_steps=normalized["attempted_steps"],
            whisper_briefing=normalized["whisper_briefing"],
            status=status,
            whisper_delivered=whisper_delivered,
            error_code=error_code,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(entry.to_json_line() + "\n")
        return entry
