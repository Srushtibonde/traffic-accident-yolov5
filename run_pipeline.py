"""
run_pipeline.py
---------------
End-to-end pipeline runner for the Traffic Accident YOLOv5 project.

Stages:
  1 – Data Ingestion       (01_data_ingestion.py)
  2 – YOLOv5 Detection     (02_yolov5_detection.py)
  3 – Accident Analysis    (03_accident_analysis.py)
  4 – AI Governance        (04_ai_governance.py)

Usage:
  python run_pipeline.py              # run all stages
  python run_pipeline.py --from 2     # resume from stage 2
  python run_pipeline.py --only 3     # run only stage 3
"""

import argparse
import importlib
import sys
import time
import traceback

STAGES = [
    (1, "src.01_data_ingestion",    "Data Ingestion (BDD100K Sample)"),
    (2, "src.02_yolov5_detection",  "YOLOv5 Object Detection"),
    (3, "src.03_accident_analysis", "Accident Risk Analysis"),
    (4, "src.04_ai_governance",     "AI Transparency & Governance"),
]


def run_stage(num, module_path, label):
    print(f"\n{'='*60}")
    print(f"  STAGE {num}: {label}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        mod = importlib.import_module(module_path)
        mod.main()
        print(f"\n  ✓  Stage {num} completed in {time.time()-t0:.1f}s")
        return True
    except Exception:
        print(f"\n  ✗  Stage {num} FAILED:")
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group()
    group.add_argument("--from", dest="from_stage", type=int, default=1)
    group.add_argument("--only", dest="only_stage", type=int)
    args = parser.parse_args()

    stages = ([s for s in STAGES if s[0] == args.only_stage]
              if args.only_stage
              else [s for s in STAGES if s[0] >= args.from_stage])

    print("\n" + "="*60)
    print("  Traffic Accident Severity Analysis")
    print("  YOLOv5 on BDD100K – Full Pipeline")
    print("="*60)

    t0, failed = time.time(), []
    for num, mod, label in stages:
        if not run_stage(num, mod, label):
            failed.append(num)

    print(f"\n{'='*60}")
    if failed:
        print(f"  Finished with errors in stage(s): {failed}")
        sys.exit(1)
    else:
        print(f"  Pipeline completed in {time.time()-t0:.1f}s")
        print("  Outputs: outputs/figures/ | outputs/reports/")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
