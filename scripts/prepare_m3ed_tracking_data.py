#!/usr/bin/env python3
"""Generate M3ED static-tracking annotation packs, GT and event stacks.

prepare: select configured-duration moving windows and create unreviewed point candidates.
finalize: export human-confirmed point/visibility annotations.
events: generate event representations using the exported GT timestamps.
all: run these stages in order; stops if annotation review is incomplete.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

from create_m3ed_track_gt import (
    DEFAULT_CONFIG, finalize_dataset, load_config, prepare_dataset,
    prepare_tracking_representations,
)


def generate(config, stage="events", force=False):
    if stage not in ("prepare", "finalize", "events", "all"):
        raise ValueError("Unknown generation stage")
    if stage in ("prepare", "all"):
        report = prepare_dataset(config, force=force)
        if not any(row["status"] in ("prepared", "exists", "previews_updated") for row in report):
            raise RuntimeError("No usable sequences; inspect prepare_report.json")
    if stage in ("finalize", "all"):
        report = finalize_dataset(config)
        if not report or any(row["status"] == "pending" for row in report):
            raise RuntimeError("Some retained tracks need human confirmation; review them before generating events")
    if stage in ("events", "all"):
        report = prepare_tracking_representations(config, SimpleNamespace(force=force))
        if not report or any(row["status"] == "skipped" for row in report):
            raise RuntimeError("Event generation incomplete; inspect representations_report.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("prepare", "finalize", "events", "all"), default="events")
    parser.add_argument("--force", action="store_true", help="Rebuild event representations or unreviewed candidates")
    args = parser.parse_args()
    report = generate(load_config(args.config), args.stage, args.force)
    print(f"Completed {args.stage}: {len(report)} report entries; config={Path(args.config)}", flush=True)


if __name__ == "__main__":
    main()
