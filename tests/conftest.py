import sys
from pathlib import Path

# Make modules in src/ importable from the tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))