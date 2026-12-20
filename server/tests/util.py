import os
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent
# chat_template.jinja, tokenizer.json, tokenizer_config.json, generation_config.json of the 4-bit snapshot;
# setup.sh fetches them into .scratch/model
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", SERVER / ".scratch" / "model"))
HAVE_MODEL = (MODEL_DIR / "tokenizer.json").is_file() and (MODEL_DIR / "chat_template.jinja").is_file()
needs_model = unittest.skipUnless(HAVE_MODEL, f"model files missing in {MODEL_DIR} (run setup.sh)")

# Muse Glimmer's chat_template.jinja, tokenizer.json, tokenizer_config.json, generation_config.json and config.json;
# setup.sh fetches them into .scratch/glimmer
GLIMMER_MODEL_DIR = Path(os.environ.get("GLIMMER_MODEL_DIR", SERVER / ".scratch" / "glimmer"))
HAVE_GLIMMER = (GLIMMER_MODEL_DIR / "tokenizer.json").is_file() and (GLIMMER_MODEL_DIR / "chat_template.jinja").is_file()
needs_glimmer = unittest.skipUnless(HAVE_GLIMMER, f"Glimmer files missing in {GLIMMER_MODEL_DIR} (run setup.sh)")
