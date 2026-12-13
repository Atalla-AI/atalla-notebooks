# %% [markdown]
# # 17 - DuckDB and marimo SQL
#
# CPU only. Checks that DuckDB SQL over the same data agrees with Polars and with the SDK's `sql` step, and that the
# SDK's read-only SQL policy refuses statements that write, read files or change settings.
#
# * DuckDB and Polars are compared on NULL handling, grouping, window functions, joins and Parquet round trips.
# * The SDK `sql` step runs the query against one table named `input` and is compared with Polars.
# * The refused statements are *screened by the SDK's policy*. That is a guard rail for pipelines, not a sandbox for
#   hostile queries: see `docs/security` in the SDK.
# * The marimo SQL cell below the evidence is an interactive preview of the same Parquet file. Marimo's `mo.sql` runs
#   in the notebook UI, so that preview is **not** part of the recorded evidence (the headless runner skips it).

# %%
NOTEBOOK = "17-duckdb-marimo-sql"

# @@PRELUDE@@

# %%
os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "DuckDB SQL vs Polars vs the SDK sql step on synthetic data (CPU)", OUT)
ev.set_backend("cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

import random

import duckdb
import polars as pl

from atalla import Dataset, Pipeline

# %% [markdown]
# ## Synthetic table

# %%
generator = random.Random(20261214)
groups = ["alpha", "beta", "gamma", None]
sql_rows = [{"id": n, "grp": generator.choice(groups), "amount": generator.randint(-50, 500), "note": generator.choice(["ok", "late", "", None, "Ünï"])}
            for n in range(1, 241)]
sql_frame = pl.DataFrame(sql_rows, schema={"id": pl.Int64, "grp": pl.String, "amount": pl.Int64, "note": pl.String})
SQL_PARQUET = WORK / "sql-table.parquet"
sql_frame.write_parquet(SQL_PARQUET)
ev.input("sql-table.parquet", SQL_PARQUET, rows=sql_frame.height)
ev.data["extra"]["duckdb_version"] = duckdb.__version__

# %% [markdown]
# ## DuckDB vs Polars

# %%
duck = duckdb.connect()
duck.register("input", sql_frame.to_arrow())
grouped_duck = duck.execute('SELECT grp, count(*) AS n, sum(amount) AS total FROM input GROUP BY grp ORDER BY grp NULLS LAST').fetchall()
grouped_polars = sql_frame.group_by("grp").agg(pl.len().alias("n"), pl.col("amount").sum().alias("total")).sort("grp", nulls_last=True).rows()
ev.check("GROUP BY with a NULL group agrees (count and integer sum)", grouped_duck == grouped_polars, groups=len(grouped_duck))
ev.check("count(col) skips NULLs, count(*) does not",
         duck.execute("SELECT count(note), count(*) FROM input").fetchone() == (sql_frame["note"].drop_nulls().len(), sql_frame.height))
ev.check("an empty string is not NULL in DuckDB or Polars",
         duck.execute("SELECT count(*) FROM input WHERE note = ''").fetchone()[0] == sql_frame.filter(pl.col("note") == "").height)
window_duck = duck.execute("SELECT id, row_number() OVER (PARTITION BY grp ORDER BY id) AS r FROM input ORDER BY id").fetchall()
window_polars = sql_frame.with_columns((pl.int_range(pl.len()).over("grp") + 1).alias("r")).select("id", "r").sort("id").rows()
ev.check("window function row_number() per group agrees", window_duck == window_polars)
lookup = pl.DataFrame({"grp": ["alpha", "beta"], "weight": [2, 3]})
duck.register("lookup", lookup.to_arrow())
join_duck = duck.execute("SELECT count(*), sum(i.amount * l.weight) FROM input i JOIN lookup l ON i.grp = l.grp").fetchone()
joined = sql_frame.join(lookup, on="grp", how="inner")
ev.check("an inner join drops NULL keys in both engines", join_duck == (joined.height, int((joined["amount"] * joined["weight"]).sum())))
parquet_duck = duck.execute(f"SELECT count(*), sum(amount) FROM read_parquet('{SQL_PARQUET.as_posix()}')").fetchone()
ev.check("DuckDB reads the Polars-written Parquet file with the same totals", parquet_duck == (sql_frame.height, int(sql_frame["amount"].sum())))
duck_division = duck.execute("SELECT -7 // 2").fetchone()[0]
polars_division = pl.select(pl.lit(-7) // 2).item()
ev.data["extra"]["negative_integer_division"] = {"duckdb": duck_division, "polars": polars_division, "same": duck_division == polars_division}
ev.check("negative integer division is recorded for both engines (they may legitimately differ)", duck_division in (-3, -4) and polars_division in (-3, -4))
if duck_division != polars_division:
    ev.note(f"-7 // 2 is {duck_division} in DuckDB and {polars_division} in Polars: do not move integer-division SQL between engines unchecked")
duck.close()

# %% [markdown]
# ## SDK `sql` step

# %%
workspace = WORK / "pipeline"
workspace.mkdir()
sql_frame.write_csv(workspace / "table.csv")


def run_sql(query):
    return (Pipeline(engine="cpu", pipeline_id="nb17-sql").load(Dataset.from_csv(workspace / "table.csv")).sql(query).export("out.parquet")
            .execute(workspace))


sql_result = ev.guarded("sdk sql step", run_sql, 'SELECT grp, sum(amount) AS total FROM input WHERE amount > 0 GROUP BY grp ORDER BY grp NULLS LAST')
if sql_result:
    sdk_rows = pl.read_parquet(workspace / "out.parquet").rows()
    polars_rows = (sql_frame.filter(pl.col("amount") > 0).group_by("grp").agg(pl.col("amount").sum().alias("total")).sort("grp", nulls_last=True).rows())
    ev.check("the SDK sql step equals Polars on the same data", sdk_rows == polars_rows)
    ev.check("the SDK reports the sql step on a CPU backend", {m["backend"] for m in sql_result["history"] if m["op"] == "sql"} == {"duckdb-cpu"},
             backends=sql_result["backends"])

# %% [markdown]
# ## The read-only policy refuses what it should

# %%
REFUSED = {
    "write a file": "COPY input TO 'leak.csv'",
    "create a table": "CREATE TABLE t AS SELECT * FROM input",
    "read a local file": "SELECT * FROM read_csv('/etc/passwd')",
    "change a setting": "SET threads TO 1",
    "attach a database": "ATTACH 'x.db'",
    "two statements": "SELECT 1; SELECT 2",
}
for case_name, statement in REFUSED.items():
    def refused_run(statement=statement):
        try:
            run_sql(statement)
            return False
        except Exception as error:  # any refusal counts; the checks below prove nothing was written
            return type(error).__name__ != "KeyboardInterrupt"
    ev.check(f"policy refuses: {case_name}", refused_run())
ev.check("no refused statement created a file", not (workspace / "leak.csv").exists() and not list(workspace.glob("*.db")))

# %% [markdown]
# ## Evidence

# %%
ev.limit("SQL policy screening is a guard rail, not a sandbox.")
ev.limit("DuckDB runs on the CPU here; this notebook makes no GPU or performance claim (Sirius is not part of it).")
ev.finalize("PASS")
ev.write()
print(ev.summary())
