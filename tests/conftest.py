import sys
from pathlib import Path

# src/ modules import each other as top-level modules (from config import ...)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
