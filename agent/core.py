"""The agent loop: the model asks for queries, reads the results, then gives a checked answer."""

import json
import math
from dataclasses import dataclass, field

from .database import SCHEMA, Database, QueryError

MAX_STEPS = 8

SYSTEM = f"""You answer questions about European day-ahead power prices with the tools. Never answer from memory.

{SCHEMA}

Rules:
- Use run_sql (DuckDB SQL) to obtain every figure. Compute differences, shares and percentages inside SQL.
- Then call final_answer once. Put in `values` each figure of the answer, as returned by SQL.
- When the answer is a zone, a day, a month or an hour, also give the price or count that justifies it.
- If the question needs something that is not in the database (another country, another period, causes, weather,
  the future...), call final_answer with answerable = false and say what is missing. Do not give a substitute figure.
- Answer in the language of the question (English or French), in one or two sentences, with units.

Example of the last call:
final_answer(answer="The average price in X was 12.34 EUR/MWh.", answerable=true, values=[12.34])"""

NUDGE = "Put this in final_answer: answer, answerable, values (every figure, as returned by SQL)."
REQUIRED = {"run_sql": ("sql",), "final_answer": ("answer", "answerable", "values")}

TOOLS = [
    {"type": "function", "function": {
        "name": "run_sql", "description": "Run one read-only SELECT on the table prices (DuckDB SQL).",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "final_answer", "description": "Give the final answer and stop.",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string", "description": "the full sentence shown to the user, with units"},
            "answerable": {"type": "boolean", "description": "false if the database cannot answer"},
            "values": {"type": "array", "items": {"type": "number"},
                       "description": "every figure of the answer, empty if answerable is false"}},
            "required": ["answer", "answerable", "values"]}}},
]


@dataclass
class Result:
    status: str  # answered, unanswerable, unverified, no_answer
    answer: str = ""
    values: list[float] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)


def same(shown: float, source: float) -> bool:
    """True if `shown` is `source`, possibly rounded (148.2 or 148 for 148.1817)."""
    if math.isclose(shown, source, rel_tol=1e-6, abs_tol=1e-9):
        return True
    text = f"{shown:.10f}".rstrip("0").rstrip(".")
    digits = len(text.split(".")[1]) if "." in text else 0
    return abs(shown) >= 10 ** -digits and abs(shown - source) <= 0.5 * 10**-digits + 1e-9


def unsupported(values: list[float], results: list[dict]) -> list[float]:
    """Figures of the answer that no query returned."""
    seen = [v for r in results for row in r["rows"] for v in row
            if isinstance(v, int | float) and not isinstance(v, bool)]
    return [v for v in values if not any(same(v, s) for s in seen)]


def run(question: str, model, db: Database, max_steps: int = MAX_STEPS) -> Result:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    out, results, tools = Result("no_answer"), [], TOOLS

    for _ in range(max_steps):
        reply = model(messages, tools)
        tools = TOOLS
        calls = reply.get("tool_calls") or []
        messages.append({"role": "assistant", "content": reply.get("content") or "", **(
            {"tool_calls": calls} if calls else {})})
        if not calls:
            # Small models often reply in plain text: only final_answer is then offered, for one turn.
            messages.append({"role": "user", "content": NUDGE})
            tools = TOOLS[-1:]
            continue
        for call in calls:
            name, content = call["function"]["name"], None
            try:
                args = json.loads(call["function"]["arguments"])
                missing = [k for k in REQUIRED.get(name, ()) if k not in args]
                if missing:
                    raise QueryError(f"Call {name} again with all its arguments. Missing: {', '.join(missing)}.")
                if name == "run_sql":
                    content = db.query(args["sql"])
                    results.append(content)
                elif name == "final_answer":
                    values = [float(v) for v in args["values"]]
                    out.answer, out.values = str(args["answer"]), values
                    if not args["answerable"]:
                        out.status = "unanswerable"
                        return out
                    bad = unsupported(values, results)
                    if values and not bad:
                        out.status = "answered"
                        return out
                    if not results:
                        raise QueryError("No query was run. Use run_sql first.")
                    out.status = "unverified"
                    raise QueryError(f"These figures are in no query result: {bad}. Run a query that returns them."
                                     if bad else "List the figures of the answer in `values`.")
                else:
                    raise QueryError(f"Unknown tool {name}.")
            except QueryError as e:
                content = {"error": str(e)}
            except (KeyError, TypeError, ValueError) as e:
                content = {"error": f"Invalid arguments: {e!r}"}
            finally:
                out.steps.append({"tool": name, "arguments": call["function"]["arguments"], "result": content})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(content)})
    return out
