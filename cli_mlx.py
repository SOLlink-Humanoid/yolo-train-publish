#!/usr/bin/env python3
"""Entry point: python cli_mlx.py secret"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_pipeline.mlx.secrets import main

if __name__ == "__main__":
    main()
