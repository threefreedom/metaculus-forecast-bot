"""Forecasting bot for Metaculus MiniBench and the seasonal FutureEval tournament.

For each new question: two web-search briefings from different vendors, then three
independent forecasts, then the median is submitted with the reasoning as a private
comment. Spending is limited to a capped, sponsored key (see budget.py).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone

from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    ReasonedPrediction,
    structure_output,
)
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)

import prompts
from budget import Budget, BudgetStop, fetch_key_status

logger = logging.getLogger("bot")

# MiniBench goes first: Metaculus decides on extra credits from a maker's first MiniBench.
# The spring name follows the pattern of earlier seasons. Override with TOURNAMENTS.
DEFAULT_TOURNAMENTS = "minibench,spring-futureeval-2027"
TEST_TOURNAMENT = "bot-testing-area"

DEFAULT_FORECASTERS = (
    "openai/gpt-6.1-sol,anthropic/claude-opus-5.6,openai/gpt-6.1-sol"
)
DEFAULT_RESEARCHERS = "openai/gpt-6.1-sol,anthropic/claude-sonnet-5.6"
DEFAULT_PARSER = "openai/gpt-6-luna"

MIN_TIME_TO_CLOSE = timedelta(minutes=10)
MAX_ATTEMPTS_PER_QUESTION = 2


def _setting(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default


def _setting_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in _setting(name, default).split(",") if item.strip()]


def _reasoning_llm(model: str, effort: str, **kwargs) -> GeneralLlm:
    return GeneralLlm(
        model=f"openrouter/{model}",
        temperature=None,
        timeout=480,
        allowed_tries=2,
        max_tokens=32_000,
        reasoning={"effort": effort},
        **kwargs,
    )


def _search_llm(model: str) -> GeneralLlm:
    # Sponsored credits cover the vendors' native search, not Exa.
    return _reasoning_llm(
        model, "medium", plugins=[{"id": "web", "engine": "native"}]
    )


class PredictionBot(ForecastBot):
    _forecaster: ContextVar[GeneralLlm | None] = ContextVar("forecaster", default=None)

    def __init__(
        self,
        *,
        forecasters: list[GeneralLlm],
        researchers: list[GeneralLlm],
        parser: GeneralLlm,
        **kwargs,
    ) -> None:
        self.forecasters = forecasters
        self.researchers = researchers
        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=len(forecasters),
            enable_summarize_research=False,
            extra_metadata_in_explanation=True,
            llms={
                "default": forecasters[0],
                "researcher": researchers[0],
                "parser": parser,
                "summarizer": parser,
            },
            parameters_to_exclude_from_config_dict=["forecasters", "researchers", "parser"],
            **kwargs,
        )

    async def run_research(self, question: MetaculusQuestion) -> str:
        prompt = prompts.research_prompt(question)
        results = await asyncio.gather(
            *(llm.invoke(prompt) for llm in self.researchers), return_exceptions=True
        )
        briefings = []
        for llm, result in zip(self.researchers, results):
            if isinstance(result, BaseException):
                logger.warning("Research with %s failed: %s", llm.model, result)
            else:
                briefings.append(f"Briefing from {llm.model}:\n{result}")
        if not briefings:
            raise RuntimeError("All research failed, so no forecast will be made")
        return "\n\n".join(briefings)

    async def _make_prediction(self, question, research):
        # Each prediction runs in its own task, so the context variable is private to it.
        notepad = await self._get_notepad(question)
        index = notepad.total_predictions_attempted % len(self.forecasters)
        self._forecaster.set(self.forecasters[index])
        return await super()._make_prediction(question, research)

    async def _reason(self, question, research: str, answer_format: str) -> str:
        llm = self._forecaster.get() or self.forecasters[0]
        answer = await llm.invoke(
            prompts.forecast_prompt(question, research, answer_format)
        )
        return f"Model: {llm.model}\n\n{answer}"

    async def _parse(self, reasoning: str, output_type, instructions: str):
        return await structure_output(
            reasoning,
            output_type,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=2,
            additional_instructions=(
                f"{instructions}\nUse only the final answer at the end of the text. "
                "If there is no final answer, say so instead of inventing one."
            ),
        )

    async def _run_forecast_on_binary(self, question: BinaryQuestion, research: str):
        reasoning = await self._reason(question, research, prompts.BINARY_FORMAT)
        parsed: BinaryPrediction = await self._parse(
            reasoning, BinaryPrediction, "Extract the final probability."
        )
        value = max(0.01, min(0.99, parsed.prediction_in_decimal))
        return ReasonedPrediction(prediction_value=value, reasoning=reasoning)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ):
        reasoning = await self._reason(
            question, research, prompts.multiple_choice_format(question.options)
        )
        parsed: PredictedOptionList = await self._parse(
            reasoning,
            PredictedOptionList,
            "Extract the final probability of every option, including those at 0%. "
            f"Option names must be exactly these: {question.options}",
        )
        return ReasonedPrediction(prediction_value=parsed, reasoning=reasoning)

    async def _run_forecast_on_numeric(self, question: NumericQuestion, research: str):
        reasoning = await self._reason(
            question,
            research,
            prompts.continuous_format(
                _bounds_text(question), question.unit_of_measure, is_date=False
            ),
        )
        percentiles: list[Percentile] = await self._parse(
            reasoning,
            list[Percentile],
            "Extract the final percentiles. Express the values in this unit: "
            f"{question.unit_of_measure or 'the unit used in the text'}. "
            f"The question's range is {question.lower_bound} to {question.upper_bound}.",
        )
        return ReasonedPrediction(
            prediction_value=NumericDistribution.from_question(percentiles, question),
            reasoning=reasoning,
        )

    async def _run_forecast_on_date(self, question: DateQuestion, research: str):
        reasoning = await self._reason(
            question,
            research,
            prompts.continuous_format(_bounds_text(question), None, is_date=True),
        )
        dates: list[DatePercentile] = await self._parse(
            reasoning,
            list[DatePercentile],
            "Extract the final percentiles as dates. Assume midnight UTC if no time is given.",
        )
        percentiles = [
            Percentile(percentile=d.percentile, value=_as_utc(d.value).timestamp())
            for d in dates
        ]
        return ReasonedPrediction(
            prediction_value=NumericDistribution.from_question(percentiles, question),
            reasoning=reasoning,
        )


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _bounds_text(question: NumericQuestion | DateQuestion) -> str:
    if isinstance(question, DateQuestion):
        low, high = question.lower_bound.date(), question.upper_bound.date()
    else:
        low = question.nominal_lower_bound
        high = question.nominal_upper_bound
        low = question.lower_bound if low is None else low
        high = question.upper_bound if high is None else high
    low_text = (
        f"The outcome is probably not below {low}, but it can be."
        if question.open_lower_bound
        else f"The outcome cannot be below {low}."
    )
    high_text = (
        f"The outcome is probably not above {high}, but it can be."
        if question.open_upper_bound
        else f"The outcome cannot be above {high}."
    )
    return f"{low_text} {high_text}"


def build_bot(client: MetaculusClient, publish: bool) -> PredictionBot:
    return PredictionBot(
        forecasters=[
            _reasoning_llm(m, "high")
            for m in _setting_list("FORECASTERS", DEFAULT_FORECASTERS)
        ],
        researchers=[
            _search_llm(m) for m in _setting_list("RESEARCHERS", DEFAULT_RESEARCHERS)
        ],
        parser=_reasoning_llm(_setting("PARSER", DEFAULT_PARSER), "low"),
        publish_reports_to_metaculus=publish,
        metaculus_client=client,
    )


def find_new_questions(
    client: MetaculusClient, tournaments: list[str], skip_forecasted: bool = True
) -> list[MetaculusQuestion]:
    """Open questions we have not answered, by tournament order, then soonest closing."""
    latest_start = datetime.now(timezone.utc) + MIN_TIME_TO_CLOSE
    found: dict[int | None, MetaculusQuestion] = {}
    failures = 0
    for tournament in tournaments:
        try:
            questions = client.get_all_open_questions_from_tournament(tournament)
        except Exception as e:
            failures += 1
            logger.warning("Could not read tournament %s: %s", tournament, e)
            continue
        logger.info("%s: %d open questions", tournament, len(questions))
        questions.sort(key=lambda q: q.close_time or datetime.max.replace(tzinfo=timezone.utc))
        for question in questions:
            if skip_forecasted and question.already_forecasted:
                continue
            if question.close_time and question.close_time < latest_start:
                continue
            found.setdefault(question.id_of_question, question)
    if failures == len(tournaments):
        raise RuntimeError("No tournament could be read. Check METACULUS_TOKEN and TOURNAMENTS.")
    return list(found.values())


def forecast_all(
    bot: PredictionBot,
    questions: list[MetaculusQuestion],
    budget: Budget,
    api_key: str,
    attempts: dict[int | None, int],
) -> tuple[int, int]:
    """Forecast one question at a time, re-checking the balance before each one."""
    succeeded = failed = 0
    for question in questions:
        key = question.id_of_question
        if attempts.get(key, 0) >= MAX_ATTEMPTS_PER_QUESTION:
            continue
        allowance = budget.allowance_for_next_question(fetch_key_status(api_key))
        attempts[key] = attempts.get(key, 0) + 1
        with MonetaryCostManager(allowance):
            report = asyncio.run(bot.forecast_question(question, return_exceptions=True))
        if isinstance(report, BaseException):
            failed += 1
            logger.error("FAILED %s: %s", question.page_url, str(report)[:500])
        else:
            succeeded += 1
            attempts[key] = MAX_ATTEMPTS_PER_QUESTION
            logger.info("DONE %s ($%.2f)", question.page_url, report.price_estimate or 0)
    return succeeded, failed


def pick_test_questions(questions: list[MetaculusQuestion]) -> list[MetaculusQuestion]:
    """One question of each supported type, to keep the smoke test cheap."""
    supported = (BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DateQuestion)
    picked: dict[type, MetaculusQuestion] = {}
    for question in questions:
        if isinstance(question, supported):
            picked.setdefault(type(question), question)
    return list(picked.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "test", "tournament"], default="check")
    parser.add_argument("--dry-run", action="store_true", help="forecast without submitting")
    parser.add_argument("--watch-minutes", type=float, default=0)
    parser.add_argument("--interval-minutes", type=float, default=15)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logger.setLevel(logging.INFO)

    missing = [n for n in ("METACULUS_TOKEN", "OPENROUTER_API_KEY") if not os.getenv(n)]
    if args.mode == "check" and missing == ["OPENROUTER_API_KEY"]:
        waiting = find_new_questions(
            MetaculusClient(), _setting_list("TOURNAMENTS", DEFAULT_TOURNAMENTS)
        )
        print(f"METACULUS_TOKEN works. {len(waiting)} new question(s) waiting.")
        print("OPENROUTER_API_KEY is not set yet, so the bot cannot forecast.")
        return 0
    if missing:
        print(f"Not set up yet, nothing was run. Missing: {', '.join(missing)}")
        return 1 if args.mode != "tournament" else 0

    api_key = os.environ["OPENROUTER_API_KEY"]
    budget = Budget.from_env()
    client = MetaculusClient()
    tournaments = (
        [TEST_TOURNAMENT]
        if args.mode == "test"
        else _setting_list("TOURNAMENTS", DEFAULT_TOURNAMENTS)
    )

    try:
        status = fetch_key_status(api_key)
        print(f"Credit left: ${status.remaining:.2f} of ${status.limit:.2f}")
        if args.mode == "check":
            waiting = find_new_questions(client, tournaments)
            print(f"Setup works. {len(waiting)} new question(s) waiting. Nothing was spent.")
            return 0

        bot = build_bot(client, publish=not args.dry_run)
        attempts: dict[int | None, int] = {}
        deadline = time.monotonic() + args.watch_minutes * 60
        total_ok = total_failed = 0
        while True:
            questions = find_new_questions(
                client, tournaments, skip_forecasted=args.mode != "test"
            )
            if args.mode == "test":
                questions = pick_test_questions(questions)
            ok, failed = forecast_all(bot, questions, budget, api_key, attempts)
            total_ok += ok
            total_failed += failed
            wait = args.interval_minutes * 60
            if time.monotonic() + wait > deadline:
                break
            time.sleep(wait)
    except BudgetStop as stop:
        print(f"Stopped without spending more: {stop}")
        return 0 if args.mode == "tournament" else 1

    print(f"Finished: {total_ok} forecast(s) made, {total_failed} failed attempt(s).")
    return 1 if total_failed and not total_ok else 0


if __name__ == "__main__":
    sys.exit(main())
