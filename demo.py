"""Zero-dataset <5-second quickstart demo for `lidar-sar-inversion`.

Synthesizes physically grounded multi-temporal Sentinel-1 SAR + Sentinel-2 MSI + Cloud Probability
+ Airborne LiDAR AGB chips, fits a leak-free `TrainOnlyNormalizer` strictly on training chips,
loads `weights/s1_s2_fusion_best.pt` if present (or runs a fresh `CrossModalAGBFusionNet`),
evaluates controlled cloud occlusion (`0%` clear sky vs `75%` heavy cloud vs `100%` optical blackout),
and prints a JSON verification report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agb_inversion.cli import run_synthetic_quickstart  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run <5s synthetic multi-modal AGB quickstart demo.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Execution device ('cpu' default for deterministic <5s verification, or 'auto'/'cuda').",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "weights" / "s1_s2_fusion_best.pt",
        help="Optional pretrained fusion checkpoint path.",
    )
    args = parser.parse_args(argv)

    report = run_synthetic_quickstart(
        weights_path=args.weights,
        device=args.device,
        num_chips=6,
        chip_size=64,
        seed=2026,
    )
    if not report["within_5s_budget"]:
        warnings.warn(
            f"Demo completed in {report['elapsed_sec']:.2f}s (exceeded 5.0s target on this host).",
            RuntimeWarning,
            stacklevel=1,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
