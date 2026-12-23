import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    NumericQuestion,
)

import budget
import main
from budget import Budget, BudgetStop, KeyStatus

NOW = datetime.now(timezone.utc)


def common(n, **kw):
    return {
        "question_text": f"Q{n}?",
        "id_of_post": n,
        "id_of_question": n,
        "page_url": f"https://www.metaculus.com/questions/{n}",
        "close_time": NOW + timedelta(hours=3),
        "already_forecasted": False,
        **kw,
    }


BINARY = BinaryQuestion(**common(1))
CHOICE = MultipleChoiceQuestion(**common(2), options=["A", "B"])
NUMERIC = NumericQuestion(
    **common(3), lower_bound=0, upper_bound=100, open_lower_bound=False, open_upper_bound=True
)
DATE = DateQuestion(
    **common(4),
    lower_bound=NOW,
    upper_bound=NOW + timedelta(days=100),
    open_lower_bound=False,
    open_upper_bound=True,
)


class FakeClient:
    def __init__(self, by_tournament=None):
        self.by_tournament = by_tournament or {}
        self.sent, self.comments = [], []

    def get_all_open_questions_from_tournament(self, tournament):
        if tournament not in self.by_tournament:
            raise ValueError("404")
        return list(self.by_tournament[tournament])

    def post_binary_question_prediction(self, qid, value):
        self.sent.append((qid, value))

    def post_numeric_question_prediction(self, qid, cdf):
        self.sent.append((qid, cdf))

    def post_multiple_choice_question_prediction(self, qid, options):
        self.sent.append((qid, options))

    def post_question_comment(self, post_id, text, *a, **kw):
        self.comments.append((post_id, text))


@pytest.fixture
def calls(monkeypatch):
    """Replace every model call with a canned answer. Records (model, prompt)."""
    log = []
    forecasts = iter(["10%", "30%", "20%"] * 20)

    async def invoke(self, prompt, system_prompt=None):
        text = str(prompt)
        log.append((self.model, text))
        if self.model.endswith("luna"):
            if "DATEQ" in text:
                return json.dumps(
                    [
                        {"percentile": p / 100, "value": (NOW + timedelta(days=p)).isoformat()}
                        for p in (5, 10, 20, 40, 50, 60, 80, 90, 95)
                    ]
                )
            if "NUMQ" in text:
                return json.dumps(
                    [{"percentile": p / 100, "value": p} for p in (5, 10, 20, 40, 50, 60, 80, 90, 95)]
                )
            if "MCQ" in text:
                return json.dumps(
                    {
                        "predicted_options": [
                            {"option_name": "A", "probability": 0.7},
                            {"option_name": "B", "probability": 0.3},
                        ]
                    }
                )
            percent = float(text.split("BINQ Probability: ")[1].split("%")[0])
            return json.dumps({"prediction_in_decimal": percent / 100})
        if "research assistant to" in text:
            return "Some briefing"
        if "Q1?" in text:
            return f"BINQ Probability: {next(forecasts)}"
        return {"Q2?": "MCQ", "Q3?": "NUMQ", "Q4?": "DATEQ"}[
            next(q for q in ("Q2?", "Q3?", "Q4?") if q in text)
        ]

    monkeypatch.setattr(GeneralLlm, "invoke", invoke)
    monkeypatch.setattr(main, "fetch_key_status", lambda key: KeyStatus(100, 50, 0))
    return log


def run(client, questions, publish=True, attempts=None):
    bot = main.build_bot(client, publish=publish)
    return main.forecast_all(bot, questions, Budget(), "k", {} if attempts is None else attempts)


def test_every_question_type_is_submitted_with_a_comment(calls):
    client = FakeClient()
    assert run(client, [BINARY, CHOICE, NUMERIC, DATE]) == (4, 0)
    sent = dict(client.sent)
    assert sent[1] == pytest.approx(0.20)  # median of 10, 30, 20
    assert sent[2]["A"] == pytest.approx(0.7, abs=0.01)
    for qid in (3, 4):
        assert len(sent[qid]) == 201
        assert sent[qid] == sorted(sent[qid])
    assert [c[0] for c in client.comments] == [1, 2, 3, 4]


def test_each_forecaster_and_researcher_is_used(calls):
    run(FakeClient(), [BINARY])
    models = [m for m, _ in calls if not m.endswith("luna")]
    expected = main.DEFAULT_FORECASTERS.split(",") + main.DEFAULT_RESEARCHERS.split(",")
    assert sorted(models) == sorted(f"openrouter/{m}" for m in expected)


def test_dry_run_sends_nothing(calls):
    client = FakeClient()
    assert run(client, [BINARY], publish=False) == (1, 0)
    assert client.sent == [] and client.comments == []


def test_no_forecast_without_research(calls, monkeypatch):
    async def fail(self, prompt, system_prompt=None):
        raise RuntimeError("down")

    monkeypatch.setattr(GeneralLlm, "invoke", fail)
    client, attempts = FakeClient(), {}
    for _ in range(3):
        run(client, [BINARY], attempts=attempts)
    assert client.sent == []
    assert attempts[1] == main.MAX_ATTEMPTS_PER_QUESTION


def test_stops_before_calling_a_model_when_credit_is_gone(calls, monkeypatch):
    monkeypatch.setattr(main, "fetch_key_status", lambda key: KeyStatus(100, 0.5, 0))
    with pytest.raises(BudgetStop):
        run(FakeClient(), [BINARY])
    assert calls == []


def test_question_selection():
    done = BinaryQuestion(**common(5, already_forecasted=True))
    closing = BinaryQuestion(**common(6, close_time=NOW + timedelta(minutes=2)))
    soon = BinaryQuestion(**common(7, close_time=NOW + timedelta(hours=1)))
    client = FakeClient({"minibench": [BINARY, done, closing, soon], "season": [BINARY, CHOICE]})
    found = main.find_new_questions(client, ["minibench", "season", "not-open-yet"])
    assert [q.id_of_question for q in found] == [7, 1, 2]
    with pytest.raises(RuntimeError):
        main.find_new_questions(client, ["not-open-yet"])


@pytest.mark.parametrize(
    "status, allowance",
    [(KeyStatus(100, 50, 0), 1.5), (KeyStatus(100, 1.8, 0), 0.8), (KeyStatus(100, 50, 9.5), 0.5)],
)
def test_allowance(status, allowance):
    assert Budget().allowance_for_next_question(status) == pytest.approx(allowance)


@pytest.mark.parametrize("status", [KeyStatus(100, 1, 0), KeyStatus(100, 50, 10)])
def test_allowance_stops(status):
    with pytest.raises(BudgetStop):
        Budget().allowance_for_next_question(status)


def test_uncapped_or_unreadable_key_is_refused(monkeypatch):
    def reply(data):
        return lambda *a, **k: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"data": data}
        )

    monkeypatch.setattr(budget.requests, "get", reply({"limit": None, "limit_remaining": None}))
    with pytest.raises(BudgetStop, match="no credit limit"):
        budget.fetch_key_status("secret-key")

    def boom(*a, **k):
        raise ConnectionError("Bearer secret-key")

    monkeypatch.setattr(budget.requests, "get", boom)
    with pytest.raises(BudgetStop) as e:
        budget.fetch_key_status("secret-key")
    assert "secret-key" not in str(e.value)


def test_check_works_before_the_credit_key_arrives(calls, monkeypatch, capsys):
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(main, "MetaculusClient", lambda: FakeClient({"minibench": [BINARY]}))
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--mode", "check"])
    assert main.main() == 0
    assert "METACULUS_TOKEN works. 1 new" in capsys.readouterr().out
    assert calls == []
