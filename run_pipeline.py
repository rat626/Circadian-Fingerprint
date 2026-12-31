"""Run everything in order:

  raw export -> hourly table -> circadian fit + body clock + HR excess
             -> fatigue risk -> Mapper -> circadian cards

  python run_pipeline.py /path/to/JID_folder        # real data
  python run_pipeline.py --hourly synthetic.csv     # skip loading, start from an hourly CSV
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sensorbio-mapper"))

from circadian import add_body_clock, add_hr_excess, fit_all, phi_to_clock  # noqa: E402
from circadian_card import save_cards  # noqa: E402
from app.export_web import build_web_data, write_site  # noqa: E402
from fatigue import add_fatigue_risk, sleep_only_flag  # noqa: E402
from mapper import run_mapper  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jid_dir", nargs="?", help="Folder with one subfolder per participant")
    parser.add_argument("--hourly", help="Start from an existing hourly CSV instead")
    parser.add_argument("--out", default=str(ROOT / "output"))
    parser.add_argument("--keep-ids", action="store_true",
                        help="Keep real Sensor Bio IDs instead of P1, P2...")
    parser.add_argument("--sample", action="store_true",
                        help="Input is made-up data (scripts/make_synthetic.py): label the website so")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Hourly table
    if args.hourly:
        hourly = pd.read_csv(args.hourly)
    elif args.jid_dir:
        from loader import load_all_participants
        hourly = load_all_participants(args.jid_dir)
    else:
        parser.error("give a JID folder or --hourly")
    if not args.keep_ids:
        # Sensor Bio IDs -> P1, P2... so screenshots and demos show no real IDs.
        # The lookup table stays in output/ (git-ignored).
        ids = sorted(hourly["person"].unique())
        aliases = {real: f"P{i + 1}" for i, real in enumerate(ids)}
        pd.Series(aliases, name="alias").to_csv(out / "aliases.csv", index_label="person_id")
        hourly["person"] = hourly["person"].map(aliases)
    hourly.to_csv(out / "combined_hourly_metrics.csv", index=False)
    print(f"[1] hourly table: {len(hourly)} rows, {hourly['person'].nunique()} people")

    # 2. Circadian fit -> body clock -> HR excess
    fits = fit_all(hourly)
    hourly = add_hr_excess(add_body_clock(hourly, fits), fits)
    fits.to_csv(out / "circadian_fits.csv", index_label="person")
    print("[2] HR lows: " + ", ".join(f"{p} {phi_to_clock(f)}" for p, f in fits["phi"].items()))

    # 3. Fatigue risk (sleep pressure + body clock) vs. sleep-only baseline
    hourly = add_fatigue_risk(hourly)
    hourly["sleep_only_flag"] = sleep_only_flag(hourly)
    hourly.to_csv(out / "hourly_with_risk.csv", index=False)
    awake = hourly[hourly["fatigue_risk"].notna()]
    changed = (awake["fatigue_flag"] != awake["sleep_only_flag"]).sum()
    print(f"[3] waking hours {len(awake)} | flagged {int(awake['fatigue_flag'].sum())} "
          f"| sleep-only flagged {int(awake['sleep_only_flag'].sum())} "
          f"| changed by body clock {changed}")

    # 4. Mapper (reuses the asleep column from the hourly table)
    print("[4] Mapper")
    prepared, graph, node_summary = run_mapper(hourly, None, out / "mapper")

    # 5. One circadian card per person
    print("[5] circadian cards")
    save_cards(hourly, fits, out / "cards")

    # 6. Website (state map + people + routine planner)
    page = write_site(build_web_data(hourly, fits, prepared, graph, node_summary,
                                     sample=args.sample), out / "web")
    # Shareable copy without anyone's hour-by-hour data (for GitHub Pages)
    public = write_site(build_web_data(hourly, fits, prepared, graph, node_summary,
                                       public=True, sample=args.sample), out / "site")
    print(f"[6] website: {page}  (local, full detail)")
    print(f"    public copy: {public}  (no hour-by-hour data; see app/deploy.py)")
    print(f"\nDone. Everything is in {out}/")
    print("Open the website with:  python app/serve.py")


if __name__ == "__main__":
    main()
