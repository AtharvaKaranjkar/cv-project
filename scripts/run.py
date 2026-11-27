"""Run pipeline stages in order.

    python scripts/run.py throughput pilot gate0      # stops for Gate 0 confirmation
    python scripts/run.py segmenters gate1            # stops for Gate 1 confirmation

Long runs: python scripts/launch.py <run_id> scripts/run.py <stages>
Every stage resumes if rerun.
"""
import argparse
import traceback

from gainnet.notify import send
from gainnet.pipeline import Pipeline
from gainnet.utils import ROOT, load_config

STAGES = ["throughput", "pilot", "gate0", "segmenters", "gate1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--config", default=ROOT / "configs" / "pipeline_inria.yaml")
    args = parser.parse_args()
    if "gate0" in args.stages and args.stages[-1] != "gate0":
        parser.error("gate0 must be last: its result has to be confirmed first")
    pipeline = Pipeline(load_config(args.config))
    for stage in args.stages:
        pipeline.say(f"=== stage {stage}")
        try:
            getattr(pipeline, stage)()
        except BaseException as exc:
            send(f"stage {stage} STOPPED",
                 f"{traceback.format_exc()[-3000:]}\nRerun the same command to resume.")
            raise
        waiting = " Waiting for your confirmation (docs/gates.md)." if stage in (
            "gate0", "gate1") else ""
        send(f"stage {stage} finished", f"Stage {stage} finished.{waiting}")


if __name__ == "__main__":
    main()
