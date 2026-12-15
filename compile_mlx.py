#!/usr/bin/env python3
"""Entry point: python compile_mlx.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.mlx.compile import main

if __name__ == "__main__":
    main()
