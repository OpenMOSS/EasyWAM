import os
from pathlib import Path

from huggingface_hub.constants import HF_HOME

HF_LEROBOT_HOME = Path(os.getenv("HF_LEROBOT_HOME", Path(HF_HOME) / "lerobot")).expanduser()
