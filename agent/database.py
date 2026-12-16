"""The only door between the model and the data: one read-only query at a time, with limits."""

import threading
from pathlib import Path

import duckdb

FILE = Path(__file__).resolve().parent.parent / "data" / "hourly_prices.parquet"
MAX_ROWS = 40
TIMEOUT = 10.0

SCHEMA = """Table prices: one row per zone and hour.
- zone (text): 'CH' Switzerland, 'FR' France, 'DE-LU' Germany-Luxembourg, 'IT-North' Northern Italy, 'AT' Austria
- hour_utc (timestamp with time zone): start of the hour
- hour_local (timestamp): the same hour in Central European time
- delivery_day (date): local day. Use it for days, months and years
- delivery_hour (integer, 0 to 23): local hour
- price (double): day-ahead price in EUR/MWh, can be negative
- n_periods (integer): 4 if the hour averages 15-minute prices, 1 if the price was hourly
Data from 2023-01-01 to 2026-12-15. France has no price on 2026-11-21. Nothing else is in the database."""


class QueryError(Exception):
    """Message meant for the model, which can correct its query."""


class Database:
    def __init__(self, file: Path = FILE, timeout: float = TIMEOUT):
        self.timeout = timeout
        self.con = duckdb.connect()
        self.con.execute("set timezone = 'UTC'")
        self.con.execute("create table prices as select * from read_parquet(?)", [str(file)])
        # From here on: no file, no network, and these settings cannot be changed back by a query.
        self.con.execute("set enable_external_access = false")
        self.con.execute("set memory_limit = '1GB'")
        self.con.execute("set lock_configuration = true")

    def query(self, sql: str) -> dict:
        try:
            statements = duckdb.extract_statements(sql)
        except duckdb.Error as e:
            raise QueryError(str(e)[:400]) from e
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise QueryError("Only one SELECT statement is allowed.")
        timer = threading.Timer(self.timeout, self.con.interrupt)
        timer.start()
        try:
            cur = self.con.execute(statements[0])
            columns = [d[0] for d in cur.description]
            rows = cur.fetchmany(MAX_ROWS + 1)
        except duckdb.InterruptException as e:
            raise QueryError(f"Query stopped after {self.timeout:g} seconds.") from e
        except duckdb.Error as e:
            raise QueryError(str(e)[:400]) from e
        finally:
            timer.cancel()
        clean = [[round(v, 4) if isinstance(v, float) else v if isinstance(v, int) else None if v is None else str(v)
                  for v in row] for row in rows[:MAX_ROWS]]
        return {"columns": columns, "rows": clean, "truncated": len(rows) > MAX_ROWS}
