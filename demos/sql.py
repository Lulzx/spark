"""Compare a fused three-column projection with an actual SQLite query."""
import sqlite3
from contextlib import closing

import numpy as np

from .runtime import execute


def project(price, cost, quantity):
    margin = price - cost
    return price * quantity, margin, margin * quantity


def run(compiler, cp):
    # Integer cents keep even the largest product exactly representable in FP32.
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE sales(price INTEGER, cost INTEGER, quantity INTEGER)")
        db.executemany("INSERT INTO sales VALUES (?, ?, ?)",
                       ((i % 2000 + 10, i % 1200, i % 25 + 1) for i in range(8193)))
        inputs = np.array(db.execute("SELECT * FROM sales ORDER BY rowid").fetchall()).T
        expected = np.array(db.execute("""
            SELECT price * quantity, price - cost, (price - cost) * quantity
            FROM sales ORDER BY rowid
        """).fetchall()).T
    _, _, profit = execute(compiler, "SQLite projection", project, inputs, expected, cp)
    print(f"  Total profit: {profit.sum(dtype=np.float64) / 100:,.2f}")
