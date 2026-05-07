"""Train all four models in sequence."""
from __future__ import annotations

import argparse
import time

from cable_system.training import train_diameter, train_multitask, train_ocr


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--diameter-steps", type=int, default=1500)
    p.add_argument("--multitask-steps", type=int, default=600)
    p.add_argument("--ocr-steps", type=int, default=1500)
    p.add_argument("--skip-diameter", action="store_true")
    p.add_argument("--skip-multitask", action="store_true")
    p.add_argument("--skip-ocr", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    if not args.skip_diameter:
        print("\n=== Training DiameterNet ===")
        train_diameter.train(steps=args.diameter_steps)
    if not args.skip_multitask:
        print("\n=== Training MultiTaskNet ===")
        train_multitask.train(steps=args.multitask_steps)
    if not args.skip_ocr:
        print("\n=== Training CRNN OCR ===")
        train_ocr.train(steps=args.ocr_steps)
    print(f"\n=== Total training time: {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
