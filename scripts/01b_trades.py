"""
Step 1b: count trades per contract in a raw Databento MBP-1 file.

What this script does
---------------------
An MBP-1 file records every change to the top of the book. Some of those
changes are trades: rows whose `action` is "T". For each contract we count
how many trades happened and how many contracts traded (the sum of `size`).

These numbers are NOT used to filter quotes (decision D7f in
DATA_CLEANING.md). They are kept as information, for example to mark which
points actually traded, or as an input to calibration weights later.

Note: the counts cover the whole downloaded window (10:00-11:00 ET on
2026-10-21), not "up to the snapshot". Using them for the 10:15 snapshot
would therefore use information from after the snapshot.

Input / output
--------------
Input : one *.mbp-1.dbn.zst file (unzip the Databento download first).
Output: one parquet file with one row per traded contract:

    instrument_id  Databento's numeric id of the contract
    n_trades       number of trade records
    volume         number of contracts traded

Usage
-----
    python 01b_trades.py <project folder> <input.mbp-1.dbn.zst> <output.parquet>
"""

import sys

import databento as db
import pandas as pd

from config import load_config


def count_trades(project_folder, input_path, output_path):
    config = load_config(project_folder)
    rows_per_chunk = config["snapshot"]["rows_per_chunk"]

    per_chunk_counts = []
    databento_store = db.DBNStore.from_file(input_path)
    for chunk in databento_store.to_df(count=rows_per_chunk):
        trades = chunk[chunk["action"] == "T"]
        if trades.empty:
            continue
        # For each contract: number of trade rows, and total traded size.
        counts = trades.groupby("instrument_id")["size"].agg(n_trades="size", volume="sum")
        per_chunk_counts.append(counts)

    # The same contract can appear in several chunks: add them up.
    result = pd.concat(per_chunk_counts).groupby(level=0).sum().reset_index()
    result.to_parquet(output_path, index=False)
    print(f"{input_path}: {len(result)} contracts traded, "
          f"{int(result['n_trades'].sum())} trades, {int(result['volume'].sum())} contracts")


if __name__ == "__main__":
    count_trades(project_folder=sys.argv[1], input_path=sys.argv[2], output_path=sys.argv[3])
