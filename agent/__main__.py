"""python -m agent "What was the average Swiss price in 2025?" """

import sys

from .core import run
from .database import Database
from .llm import ChatModel


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    r = run(" ".join(sys.argv[1:]), ChatModel(), Database())
    for s in r.steps:
        if s["tool"] == "run_sql":
            print("SQL:", s["arguments"])
    print(f"[{r.status}] {r.answer}")


if __name__ == "__main__":
    main()
