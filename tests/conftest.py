"""conftest: корінь проєкту в sys.path, щоб тести імпортували модулі напряму."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
