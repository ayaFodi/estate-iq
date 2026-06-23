import sys
from pathlib import Path

# Ensure the service root is importable as `app` regardless of where pytest is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent))
