"""Human-in-the-loop review queue.

Eval results the judge could not score, or where the judge disagrees
with the deterministic rule check, land here as ``pending`` items. A
human reviews each one and records a decision:

* ``approve`` -- accept the judge's score.
* ``reject`` -- the judge's score was wrong; the item is marked incorrect.
* ``override`` -- set the final score explicitly (``--score 0|1``).

Decisions are stored in the same JSONL file, with the reviewer note
and a timestamp, so the final eval numbers are auditable: every
overridden score shows who changed it and why.

CLI::

    python -m llm_observability.review_queue list --queue results/review_queue.jsonl
    python -m llm_observability.review_queue decide --queue results/review_queue.jsonl \\
        --id q03 --decision override --score 1 --note "Answer is correct; judge misread it."
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

VALID_DECISIONS = ("approve", "reject", "override")


class ReviewQueue:
    """JSONL-backed queue of eval items awaiting human review."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.items: list[dict] = []
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.items.append(json.loads(line))

    def add(self, item: dict) -> dict:
        """Add one pending item (must carry a unique ``id``)."""
        entry = {
            **item,
            "status": "pending",
            "decision": None,
            "final_score": item.get("judge_score"),
            "reviewer_note": None,
            "reviewed_at": None,
        }
        self.items.append(entry)
        self._save()
        return entry

    def list_pending(self) -> list[dict]:
        """Items still awaiting a human decision."""
        return [i for i in self.items if i["status"] == "pending"]

    def decide(
        self, item_id: str, decision: str, score: int | None = None, note: str | None = None
    ) -> dict:
        """Record a human decision on one item."""
        if decision not in VALID_DECISIONS:
            raise ValueError(f"decision must be one of {VALID_DECISIONS}")
        for item in self.items:
            if item["id"] == item_id:
                if item["status"] != "pending":
                    raise ValueError(f"item {item_id} already reviewed ({item['status']})")
                if decision == "override" and score not in (0, 1):
                    raise ValueError("override needs --score 0 or 1")
                if decision == "approve":
                    final = item.get("judge_score")
                elif decision == "reject":
                    judge = item.get("judge_score")
                    final = (1 - judge) if judge in (0, 1) else 0
                else:
                    final = score
                item["status"] = "reviewed"
                item["decision"] = decision
                item["final_score"] = final
                item["reviewer_note"] = note
                item["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                self._save()
                return item
        raise KeyError(f"no item with id {item_id}")

    def summary(self) -> dict:
        """Counts of pending / reviewed items and final-score totals."""
        pending = self.list_pending()
        reviewed = [i for i in self.items if i["status"] == "reviewed"]
        return {
            "total": len(self.items),
            "pending": len(pending),
            "reviewed": len(reviewed),
            "final_correct": sum(1 for i in reviewed if i.get("final_score") == 1),
            "final_incorrect": sum(1 for i in reviewed if i.get("final_score") == 0),
        }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for item in self.items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Human-in-the-loop review queue.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="List pending items.")
    p_list.add_argument("--queue", required=True)
    p_decide = sub.add_parser("decide", help="Record a decision on one item.")
    p_decide.add_argument("--queue", required=True)
    p_decide.add_argument("--id", required=True)
    p_decide.add_argument("--decision", required=True, choices=VALID_DECISIONS)
    p_decide.add_argument("--score", type=int, choices=[0, 1])
    p_decide.add_argument("--note")
    args = parser.parse_args()
    queue = ReviewQueue(args.queue)
    if args.command == "list":
        pending = queue.list_pending()
        print(f"{len(pending)} pending item(s) in {args.queue}")
        for item in pending:
            print(
                f"- {item['id']}: Q: {item.get('question')}\n"
                f"  expected={item.get('expected')!r} answer={item.get('answer')!r} "
                f"judge={item.get('judge_score')} rule_correct={item.get('rule_correct')}"
            )
        print("summary:", queue.summary())
    else:
        decided = queue.decide(args.id, args.decision, args.score, args.note)
        print(f"decided {args.id}: {decided['decision']} -> final_score={decided['final_score']}")
        print("summary:", queue.summary())


if __name__ == "__main__":
    main()
