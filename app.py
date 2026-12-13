import sys
import runpy
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT_DIR))

APP_FILE = ROOT_DIR / "app" / "app.py"

runpy.run_path(str(APP_FILE), run_name="__main__")
