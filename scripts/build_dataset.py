"""Download (if needed) and build the chase-state dataset.

    python scripts/build_dataset.py
"""
import argparse
import json
import logging

import numpy as np

from iplwp import config, data, features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    data.download(force=args.force_download)
    matches, balls = data.load_raw()
    matches = data.prepare_matches(matches)
    balls = data.prepare_balls(balls)

    mt = data.build_match_table(matches, balls)
    mt = features.add_match_context(mt)   # elo etc. use *all* matches, incl. ties/DLS
    usable = mt[mt["usable"]]

    # resource table only from training seasons, so the test years stay unseen
    R = features.resource_table(balls, mt, range(2008, config.TRAIN_END + 1))
    states = features.chase_states(balls, usable, R)

    config.PROC_DIR.mkdir(parents=True, exist_ok=True)
    mt.to_csv(config.PROC_DIR / "matches.csv", index=False)
    config.MODEL_DIR.mkdir(exist_ok=True)
    with open(config.MODEL_DIR / "context.json", "w") as f:
        json.dump(features.current_context(mt), f, indent=2)
    np.savetxt(config.MODEL_DIR / "resource_table.csv", R, delimiter=",", fmt="%.5f")
    states.to_parquet(config.PROC_DIR / "chase_states.parquet", index=False)
    logging.info("wrote %d matches, %d chase states (%d non-terminal)",
                 len(mt), len(states), (~states["terminal"]).sum())


if __name__ == "__main__":
    main()
