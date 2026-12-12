"""Aggregate exported measurements without returning personal or request identifiers."""

import json

from .storage import connect


def summarize(records, *, successful_scenarios=None):
    """The evaluator supplies scenario successes. HTTP success alone is not a pass."""
    count = len(records)
    if not count:
        return {"requests": 0}
    totals = {field: sum(row[field] for row in records)
              for field in ("llm_calls", "llm_input_tokens", "llm_output_tokens", "retries")}
    cost = None
    if all(row["cost_usd"] is not None for row in records):
        cost = sum(row["cost_usd"] for row in records)
    return {
        "requests": count,
        **{state + "_rate": sum(row["state"] == state for row in records) / count
           for state in ("completed", "failed", "limited", "cancelled")},
        "retried_rate": sum(row["retries"] > 0 for row in records) / count,
        "replayed_rate": sum(row["outcome"] == "replay" for row in records) / count,
        "usage_complete": all(row["usage_complete"] for row in records),
        "totals": totals,
        "per_request": {key: value / count for key, value in totals.items()},
        "usd_per_request": cost / count if cost is not None else None,
        "usd_per_successful_scenario": cost / successful_scenarios if cost is not None and successful_scenarios else None,
    }


if __name__ == "__main__":
    with connect() as db:
        rows = db.execute("SELECT details FROM request_metrics").fetchall()
    print(json.dumps(summarize([row[0] for row in rows]), indent=2))
