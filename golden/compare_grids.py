"""Compare two grid directories day by day: sorted rows of the fills and cycles tables.

A rebuilt grid must equal the one before it wherever the change was not meant to act;
where it differs this prints which cells and scenarios.

    compare_grids.py <grid A> <grid B>
"""
import glob, os, sys
import pyarrow.parquet as pq

a, b = sys.argv[1], sys.argv[2]
keys = {"fills": ["coin", "cell", "scenario", "time_ns", "buy", "price", "quantity"], "cycles": ["coin", "cell", "scenario", "entry_ns", "exit_ns"]}
for table, key in keys.items():
    days_a = {os.path.basename(f) for f in glob.glob(f"{a}/tables/{table}/*.parquet")}
    days_b = {os.path.basename(f) for f in glob.glob(f"{b}/tables/{table}/*.parquet")}
    same = rows = 0
    differing = []
    for day in sorted(days_a & days_b):
        x = pq.read_table(f"{a}/tables/{table}/{day}").to_pandas().sort_values(key).reset_index(drop=True)
        y = pq.read_table(f"{b}/tables/{table}/{day}").to_pandas().sort_values(key).reset_index(drop=True)
        cols = [c for c in x.columns if c in y.columns]
        rows += len(x)
        if len(x) == len(y) and x[cols].equals(y[cols]):
            same += 1
        else:
            both = x[cols].merge(y[cols], how="outer", indicator=True)
            only = both[both["_merge"] != "both"]
            differing.append((day, len(x), len(y), dict(only.groupby(["cell", "scenario"]).size())))
    print(f"{table}: {len(days_a & days_b)} common days ({len(days_a - days_b)} only in A, {len(days_b - days_a)} only in B), {rows} rows in A, {same} days identical")
    for day, n, m, where in differing[:12]:
        print(f"   differs {day}: {n} vs {m} rows; {where}")
