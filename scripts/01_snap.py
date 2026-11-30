"""
Step 1: build quote snapshots from a raw Databento MBP-1 file.

What this script does
---------------------
The raw file contains every change to the best bid / best ask (top of book)
of every contract in one product, for one hour. That is millions of rows.

For calibration we do not need every change. We need a "photo" of the market
at a few fixed moments (the snapshot times): for each contract, what were the
best bid and best ask at that moment?

The answer for one contract is simply: the LAST quote update that happened
at or before the snapshot time. This is called an "as-of" lookup.

Why read the file in chunks
---------------------------
The largest file has about 29 million rows, which does not fit comfortably in
3 GB of memory. So we read 1 million rows at a time and only remember, per
contract, the latest quote seen so far. The rows are stored in time order,
so a quote from a later chunk always replaces one from an earlier chunk.

Input / output
--------------
Input : one *.mbp-1.dbn.zst file (unzip the Databento download first).
Output: one parquet file with one row per (contract, snapshot time):

    instrument_id  Databento's numeric id of the contract
    bid_px_00      best bid price at the snapshot
    ask_px_00      best ask price at the snapshot
    bid_sz_00      number of contracts offered at the best bid
    ask_sz_00      number of contracts offered at the best ask
    action         type of the last event (A=add, C=cancel, M=modify, T=trade...)
    last_update    exchange timestamp of that last event
    snap_time      the snapshot time this row belongs to
    n_upd_5min     how many updates this contract had in the window before
                   the snapshot (5 minutes by default; a rough activity measure)

The contract details (strike, expiry, call/put) are NOT in this file.
They are added in step 2 by joining on instrument_id.

Settings (snapshot times, chunk size, ...) come from config.yaml.

Usage
-----
    python 01_snap.py <project folder> <input.mbp-1.dbn.zst> <output.parquet>
"""

import sys
import time

import databento as db
import pandas as pd

from config import load_config

# Quote columns we keep (besides the timestamp), to save memory.
QUOTE_COLUMNS = [
    "instrument_id",
    "bid_px_00",      # "_00" means level 0 of the book, i.e. the best price
    "ask_px_00",
    "bid_sz_00",
    "ask_sz_00",
    "action",
]


def update_latest_quotes(latest_so_far, new_rows):
    """
    Keep only the most recent quote per contract.

    `latest_so_far` holds the latest quote per contract from earlier chunks
    (or None at the start). `new_rows` are rows from the current chunk.
    Because new_rows come later in time, putting them after the old rows and
    keeping the LAST occurrence of each instrument_id gives the newest quote.
    """
    if latest_so_far is None:
        combined = new_rows
    else:
        combined = pd.concat([latest_so_far, new_rows])
    return combined.drop_duplicates("instrument_id", keep="last")


def update_activity_counts(counts_so_far, new_rows):
    """Add up, per contract, how many updates fall in the activity window."""
    new_counts = new_rows.groupby("instrument_id").size()
    if counts_so_far is None:
        return new_counts
    return counts_so_far.add(new_counts, fill_value=0)


def build_snapshots(project_folder, input_path, output_path):
    config = load_config(project_folder)
    snapshot_times = config["snapshot_times_utc"]
    time_column = config["snapshot"]["timestamp_column"]          # D0a
    rows_per_chunk = config["snapshot"]["rows_per_chunk"]
    activity_window = pd.Timedelta(minutes=config["snapshot"]["activity_window_minutes"])

    start_clock = time.time()
    databento_store = db.DBNStore.from_file(input_path)

    # One running result per snapshot time.
    latest_quotes = {snap: None for snap in snapshot_times}
    activity_counts = {snap: None for snap in snapshot_times}
    total_rows = 0

    # to_df(count=N) returns an iterator that yields N rows at a time.
    for chunk in databento_store.to_df(count=rows_per_chunk):
        # The time index (ts_recv) becomes a normal column, so both
        # timestamps are available; keep only the one chosen in the config.
        chunk = chunk.reset_index()[[time_column] + QUOTE_COLUMNS]
        total_rows += len(chunk)

        for snap in snapshot_times:
            # Rows that happened at or before this snapshot.
            before_snapshot = chunk[chunk[time_column] <= snap]
            if before_snapshot.empty:
                continue

            latest_quotes[snap] = update_latest_quotes(latest_quotes[snap], before_snapshot)

            # Rows in the window before the snapshot, for the activity count.
            in_window = before_snapshot[before_snapshot[time_column] > snap - activity_window]
            if not in_window.empty:
                activity_counts[snap] = update_activity_counts(activity_counts[snap], in_window)

    # Stack the snapshots into one table.
    snapshot_tables = []
    for snap in snapshot_times:
        table = latest_quotes[snap].copy()
        table["snap_time"] = snap
        counts = activity_counts[snap]
        if counts is None:
            table["n_upd_5min"] = 0
        else:
            # Contracts with no update in the window get 0 instead of NaN.
            table["n_upd_5min"] = table["instrument_id"].map(counts).fillna(0).astype(int)
        snapshot_tables.append(table)

    result = pd.concat(snapshot_tables, ignore_index=True)
    result = result.rename(columns={time_column: "last_update"})
    result.to_parquet(output_path, index=False)

    seconds = time.time() - start_clock
    print(f"{input_path}: {total_rows:,} rows -> {len(result)} snapshot rows in {seconds:.0f}s")


if __name__ == "__main__":
    build_snapshots(project_folder=sys.argv[1], input_path=sys.argv[2], output_path=sys.argv[3])
