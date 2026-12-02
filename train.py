"""Convenience entry point for the RetinaGuard five-grade DR training run.

Usage:
    python train.py --config configs/default.yaml
"""
import sys
from retinaguard.cli import main

if __name__ == "__main__":
    # Preserve the familiar train.py workflow while reusing the CLI implementation.
    sys.argv.insert(1, "train-grading")
    main()
