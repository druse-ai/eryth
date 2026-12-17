import os
import sys
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER))
# chat_template.jinja, tokenizer.json, tokenizer_config.json, generation_config.json of the 4-bit snapshot;
# setup.sh fetches them into .scratch/model
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", SERVER / ".scratch" / "model"))
HAVE_MODEL = (MODEL_DIR / "tokenizer.json").is_file() and (MODEL_DIR / "chat_template.jinja").is_file()
needs_model = unittest.skipUnless(HAVE_MODEL, f"model files missing in {MODEL_DIR} (run setup.sh)")
