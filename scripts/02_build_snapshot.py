"""
Step 2: attach contract details to the snapshots.

What this script does
---------------------
The snapshot files from step 1 only know each contract by a number
(instrument_id). They do not say which strike, expiry or call/put it is.

That information lives in Databento's "definition" files: one row per
contract with its strike, expiration, call/put flag and underlying future.
This script:

  1. reads the definition files and keeps only single contracts,
  2. reads all snapshot files from step 1,
  3. joins the two tables on instrument_id,
  4. adds the mid price, and saves one combined table.

The result, snapshot_joined.parquet, is the starting point for cleaning,
implied volatility and calibration.

Which definition files and which contracts to keep come from config.yaml.

Folder layout expected
----------------------
    <project>/config.yaml
    <project>/data/raw/definitions/   *.definition.dbn.zst   (from Databento)
    <project>/data/processed/         snap_raw_*.parquet     (from step 1)

Usage
-----
    python 02_build_snapshot.py <project folder>

Output: <project>/data/processed/snapshot_joined.parquet
"""

import sys

import databento as db
import pandas as pd

from config import load_config

# Columns from the definition file that we carry over.
DEFINITION_COLUMNS = [
    "instrument_id",
    "raw_symbol",        # exchange symbol of the contract
    "asset",             # product code, e.g. QN4, QNE, QN3, NQ
    "instrument_class",  # C = call, P = put, F = future
    "expiration",        # expiry time (UTC)
    "strike_price",      # NaN for futures
    "underlying",        # the future the option is written on, e.g. NQZ6
]


def load_definitions(config):
    """Read the definition files and return one row per single contract."""
    settings = config["definitions"]

    tables = []
    for date in settings["file_dates"]:                                   # D0d
        for path in sorted(config["raw_definitions_folder"].glob(f"*{date}.definition.dbn.zst")):
            # to_df() puts the receive time (ts_recv) in the index;
            # reset_index() turns it into a normal column we can sort on.
            tables.append(db.DBNStore.from_file(path).to_df().reset_index())
    definitions = pd.concat(tables, ignore_index=True)

    # D0c. Keep calls, puts and futures. This alone drops every multi-leg
    # strategy (class T = option spread, M = option + future, S = futures
    # spread), whose price is for the whole package, not for one contract.
    keep = definitions["instrument_class"].isin(settings["keep_instrument_classes"])

    # Some single options were created by traders during the day; they are
    # flagged user_defined_instrument = "Y". The config decides whether to keep them.
    if not settings["keep_user_created_single_options"]:
        keep &= definitions["user_defined_instrument"] == "N"
    definitions = definitions[keep]

    # The same contract is re-published several times (every session, and
    # when something changes). Sort by time and keep the newest version.
    definitions = definitions.sort_values("ts_recv")
    definitions = definitions.drop_duplicates("instrument_id", keep="last")

    return definitions[DEFINITION_COLUMNS]


def load_snapshots(config):
    """Read and stack all snapshot files produced by step 1."""
    paths = sorted(config["processed_folder"].glob("snap_raw_*.parquet"))
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def build_joined_table(project_folder):
    config = load_config(project_folder)
    definitions = load_definitions(config)
    snapshots = load_snapshots(config)

    # Left join: keep every snapshot row, add contract details where found.
    joined = snapshots.merge(definitions, on="instrument_id", how="left")

    # Rows without details are contracts we chose not to keep (strategies,
    # and possibly user-created options). Report how many, then drop them.
    no_details = joined["raw_symbol"].isna()
    print(f"snapshot rows dropped (no kept contract details): {no_details.sum()}")
    joined = joined[~no_details]

    # Mid price = halfway between best bid and best ask.
    joined["mid"] = (joined["bid_px_00"] + joined["ask_px_00"]) / 2

    output_path = config["processed_folder"] / "snapshot_joined.parquet"
    joined.to_parquet(output_path, index=False)
    print(f"saved {len(joined)} rows to {output_path}")
    return joined


if __name__ == "__main__":
    build_joined_table(sys.argv[1])
