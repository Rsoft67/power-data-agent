# Power data agent

An LLM agent that answers questions in English or French about European power prices. It writes its own SQL queries,
reads the results, corrects its errors, and cannot present a figure as verified if no query returned it.

Data: 5 price zones, hour by hour, from 1 January 2023 to 15 December 2026, taken from
[european-power-prices](https://github.com/Rsoft67/european-power-prices).

## Results

30 test questions with known answers, run once with a small open model (Qwen 2.5, 7 billion parameters) on a free
GitHub machine without GPU. The agent was adjusted on 8 other
questions: 1 right answer before the last correction (see below), 8 after.

| Questions | Right answers |
|---|---|
| Figures | 15 / 21 |
| A zone, a date, an hour | 4 / 4 |
| No answer in the data (Poland, temperature, 2019...) | 4 / 5 |
| **All** | **23 / 30 (77%)** |

Median time: 61 seconds per question.

What I take from it:

- **Checking the figures is useful but not enough.** 22 answers passed the check and 4 of them are wrong. The figure
  does come from the database, but the query does not answer the question: for "the share of hours with a negative
  price", the model kept only the negative hours and found 100%.
- **The check never had to stop an invented figure in this test.** It stopped two answers only because the model gave a
  date or an hour as a number. One of them was wrong. The other is counted as right, but by luck: the model looked for
  the lowest price instead of the lowest average, and both fall at 13:00.
- **The model fails on multi-step SQL**: daily spread, comparison of two zones, median.
- **It can accept a meaningless question**: asked for Swiss imports in GWh, which are not in the data, it multiplied
  prices by a number of periods.

30 questions is a small sample: the 95% confidence interval goes from 59% to 88%. I have not measured a larger model.
Every question and answer: [`reports/`](reports).

## How it works

```
question ─► model ─► run_sql ─► read-only database ─► result or error ─┐
              ▲                                                        │
              └──────────────── 8 steps at most ◄──────────────────────┘
              └─► final_answer ─► is each figure in a query result? ─► yes: answered
                                                                   └─► no: sent back to the model
```

- **`agent/database.py`**: one SELECT at a time, no access to files or the network, settings locked, 10 seconds and 40
  rows at most. The tests try to write, to read other files and to unlock the settings.
- **`agent/core.py`**: the loop and the figure check, without any framework.
- **`agent/llm.py`**: any service with the OpenAI chat format (Ollama, vLLM, OpenAI, Mistral...).
- **`eval/`**: the questions, each with its reference SQL query, and the scoring.

Small models often write their answer as plain text instead of calling `final_answer`. The next reply is then
constrained to the JSON schema of that tool. This is the correction that took the 8 adjustment questions from 1 to 8.

## Try it

```
pip install -e .
ollama pull qwen2.5:7b
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b
python -m agent "What was the average Swiss price in 2025?"
python -m eval.run --set test
```

25 tests, without any model: `pip install -e ".[dev]" && pytest`. The evaluation runs on GitHub Actions.

Built with the help of an AI coding assistant.
