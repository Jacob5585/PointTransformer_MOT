import sys
from pathlib import Path
current_dir = Path(__file__).resolve().parent
pointcept_path = current_dir.parent / "Pointcept"
sys.path.append(str(pointcept_path))