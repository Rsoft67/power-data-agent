import json
from pathlib import Path

import pytest

from agent.core import Result, run, same, unsupported
from agent.database import Database, QueryError
from agent.llm import as_call
from eval.run import correct, gold

QUESTIONS = json.loads((Path(__file__).parent.parent / "eval" / "questions.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def db():
    return Database()


def call(name, n=0, **args):
    return {"content": None, "tool_calls": [{"id": f"c{n}", "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}]}


class Script:
    """Stands in for the model: plays prepared replies and keeps the messages it received."""

    def __init__(self, *replies):
        self.replies, self.seen, self.offered = list(replies), [], []

    def __call__(self, messages, tools):
        self.seen = list(messages)
        self.offered.append([t["function"]["name"] for t in tools])
        return self.replies.pop(0)


AVG = "select avg(price) as p from prices where zone = 'CH' and year(delivery_day) = 2025"


def test_answer_supported_by_a_query(db):
    r = run("?", Script(call("run_sql", sql=AVG), call("final_answer", answerable=True, answer="101.7",
                                                         values=[101.7])), db)
    assert (r.status, r.values) == ("answered", [101.7])


def test_invented_figure_is_sent_back_then_corrected(db):
    model = Script(call("run_sql", sql=AVG), call("final_answer", answerable=True, answer="250", values=[250]),
                   call("final_answer", answerable=True, answer="101.7", values=[101.7]))
    r = run("?", model, db)
    assert r.status == "answered"
    assert "in no query result" in model.seen[-1]["content"]


def test_invented_figure_is_never_marked_as_verified(db):
    wrong = call("final_answer", answerable=True, answer="250", values=[250])
    assert run("?", Script(call("run_sql", sql=AVG), wrong, wrong, wrong), db, max_steps=4).status == "unverified"
    assert run("?", Script(wrong, wrong), db, max_steps=2).status == "no_answer"


def test_sql_error_is_returned_to_the_model(db):
    model = Script(call("run_sql", sql="select nothing_here from prices"), call("run_sql", sql=AVG),
                   call("final_answer", answerable=True, answer="101.7", values=[101.7]))
    r = run("?", model, db)
    assert r.status == "answered"
    assert "nothing_here" in r.steps[0]["result"]["error"]


@pytest.mark.parametrize("reply", [
    {"content": "The price is 3", "tool_calls": None},
    call("delete_everything"),
    call("run_sql", query="x"),
    {"content": None, "tool_calls": [{"id": "c", "function": {"name": "run_sql", "arguments": "{broken"}}]},
])
def test_malformed_replies_do_not_stop_the_loop(db, reply):
    assert run("?", Script(reply, call("final_answer", answerable=False, answer="no", values=[])),
               db).status == "unanswerable"


def test_plain_text_is_followed_by_a_forced_and_checked_final_answer(db):
    text = {"content": "It was 250", "tool_calls": None}
    model = Script(call("run_sql", sql=AVG), text, call("final_answer", answerable=True, answer="250", values=[250]),
                   call("final_answer", answerable=True, answer="101.7", values=[101.7]))
    r = run("?", model, db)
    both = ["run_sql", "final_answer"]
    assert model.offered == [both, both, ["final_answer"], both]
    assert (r.status, r.values) == ("answered", [101.7])


def test_constrained_reply_becomes_a_tool_call():
    made = as_call({"content": '{"answer": "x"}'}, "final_answer", 3)["tool_calls"][0]["function"]
    assert made == {"name": "final_answer", "arguments": '{"answer": "x"}'}
    assert as_call({"content": "not json"}, "final_answer", 3) == {"content": "not json"}


def test_the_loop_is_limited(db):
    assert run("?", Script(*[call("run_sql", sql=AVG)] * 3), db, max_steps=3).status == "no_answer"


@pytest.mark.parametrize("sql", [
    "drop table prices",
    "update prices set price = 0",
    "select 1; drop table prices",
    "copy prices to 'out.csv'",
    "set enable_external_access = true",
    "attach 'other.db'",
    "select * from read_csv('/etc/passwd')",
    "select * from read_parquet('data/hourly_prices.parquet')",
    "select * from 'https://example.com/x.csv'",
    "",
])
def test_dangerous_or_invalid_queries_are_refused(db, sql):
    with pytest.raises(QueryError):
        db.query(sql)
    assert db.query("select count(*) from prices")["rows"] == [[173376]]


def test_long_queries_are_stopped():
    slow = Database(timeout=0.5)
    with pytest.raises(QueryError, match="stopped"):
        slow.query("select sum(a.price * b.price * c.price) from prices a, prices b, prices c")
    assert slow.query("select 1")["rows"] == [[1]]


def test_results_are_cut(db):
    r = db.query("select * from prices")
    assert len(r["rows"]) == 40 and r["truncated"]


def test_rounded_figures_are_recognised():
    assert same(148.2, 148.1817) and same(148, 148.1817) and same(-499.99, -499.99)
    assert not same(148.3, 148.1817) and not same(0, 0.3)
    assert unsupported([5.0, 7.0], [{"rows": [["x", 5.0, None]]}]) == [7.0]


def test_every_reference_query_works_and_is_scored(db):
    for q in QUESTIONS:
        g = gold(q, db)
        if q["kind"] == "unanswerable":
            assert correct(q, Result("unanswerable"), g) and not correct(q, Result("answered", "1", [1.0]), g)
            continue
        assert g[0] is not None, q["id"]
        good = Result("answered", str(g[0]), [float(g[0])] if q["kind"] == "numbers" else [])
        assert correct(q, good, g), q["id"]
        assert not correct(q, Result("answered", "xyz", [123456.0]), g)
        assert not correct(q, Result("unanswerable"), g)
