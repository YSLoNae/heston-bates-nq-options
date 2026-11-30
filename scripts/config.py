"""
Load config.yaml and turn it into ready-to-use Python values.

All scripts call `load_config(project_folder)` instead of hard-coding dates,
times or thresholds. The main extra work done here is converting snapshot
times from New York time to UTC timestamps, because the market data is
stored in UTC.
"""

from pathlib import Path

import pandas as pd
import yaml

CONFIG_FILE_NAME = "config.yaml"


def local_time_to_utc(trade_date, local_time, timezone):
    """'2026-10-21' + '10:30' in New York time -> UTC timestamp."""
    local = pd.Timestamp(f"{trade_date} {local_time}").tz_localize(timezone)
    return local.tz_convert("UTC")


def load_config(project_folder):
    project_folder = Path(project_folder)
    with open(project_folder / CONFIG_FILE_NAME, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    date = config["trade_date"]
    timezone = config["exchange_timezone"]

    # Ready-made UTC timestamps for the scripts.
    config["snapshot_times_utc"] = [
        local_time_to_utc(date, t, timezone) for t in config["snapshot_times"]
    ]
    config["main_snapshot_utc"] = local_time_to_utc(date, config["main_snapshot"], timezone)

    # Absolute folder paths.
    config["raw_definitions_folder"] = project_folder / config["paths"]["raw_definitions"]
    config["processed_folder"] = project_folder / config["paths"]["processed"]
    return config
