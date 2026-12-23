# Metaculus forecasting bot

Forecasts on MiniBench and the seasonal FutureEval tournament with no human in the loop.

1. Two models from different vendors search the web and write briefings.
2. Three forecasts are made independently from those briefings.
3. The median is submitted, with the reasoning as a private comment.

**Spending guard (`budget.py`).** The bot refuses to run on a key without a credit limit. Before every question it reads the key's balance and stops at the reserve, the daily cap, or if the balance cannot be read.

| Secret | |
| --- | --- |
| `METACULUS_TOKEN` | token of the bot account |
| `OPENROUTER_API_KEY` | the sponsored key |

| Variable | Default |
| --- | --- |
| `BOT_ENABLED` | unset. Set to `true` to start scheduled runs |
| `TOURNAMENTS` | `minibench,spring-futureeval-2027` |
| `MAX_USD_PER_QUESTION` | `1.5` |
| `MAX_USD_PER_DAY` | `10` |

Tests: `pip install -r requirements.txt pytest && pytest`

Built on [forecasting-tools](https://github.com/Metaculus/forecasting-tools).
