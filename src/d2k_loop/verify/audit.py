"""Audit log: every check and every corrective action, per library point."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class AuditLog:
    records: list[dict] = field(default_factory=list)

    def add(self, subject: str, stage: str, check: str, status: str,
            value: float | None = None, threshold: float | None = None,
            action: str | None = None, detail: str | None = None) -> None:
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "subject": subject,
               "stage": stage, "check": check, "status": status}
        for k, v in (("value", value), ("threshold", threshold),
                     ("action", action), ("detail", detail)):
            if v is not None:
                rec[k] = v
        self.records.append(rec)

    def for_subject(self, subject: str) -> list[dict]:
        return [r for r in self.records if r["subject"] == subject]

    def verdict(self, subject: str) -> str:
        """FAIL if any check failed; WARN if an unresolved warning remains.

        A WARN carrying an action is a refinement step and is judged by the
        check that follows it, so it does not count on its own.
        """
        recs = self.for_subject(subject)
        if any(r["status"] == FAIL for r in recs):
            return FAIL
        if any(r["status"] == WARN and "action" not in r for r in recs):
            return WARN
        return PASS

    def write(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "audit.jsonl", "w") as f:
            for r in self.records:
                f.write(json.dumps(r) + "\n")
        rows = [r for r in self.records if r["status"] != PASS or "action" in r]
        lines = ["| Subject | Stage | Check | Status | Value | Detail |",
                 "|---|---|---|---|---|---|"]
        for r in rows:
            val = "" if "value" not in r else f"{r['value']:.4g}"
            note = "; ".join(str(r[k]) for k in ("action", "detail") if k in r)
            lines.append(f"| {r['subject']} | {r['stage']} | {r['check']} "
                         f"| {r['status']} | {val} | {note} |")
        if len(lines) == 2:
            lines.append("| – | – | – | all checks passed | – | – |")
        (out / "audit.md").write_text(
            "Checks that did not pass cleanly.\n\n" + "\n".join(lines) + "\n")
