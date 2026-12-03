import sys
from pathlib import Path

# Make the "modules" package (at the repo root) importable from the tests, the same way the scripts in base-code/
# and plotting/ reach it through their "modules" symlinks
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
