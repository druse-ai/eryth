"""eryth: Metal inference engine for LLMs on Apple Silicon, from druse.ai.

The wheel installs one native binary, `eryth` (engine and OpenAI-compatible server), into the environment's
scripts dir; this package only carries the version and `python -m eryth`.
"""
from importlib.metadata import version as _version

__version__ = _version("eryth")
