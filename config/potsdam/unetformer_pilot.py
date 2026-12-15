"""Potsdam UNetFormer pilot stage. Shared settings: tools/potsdam_runtime.py."""
from tools.potsdam_runtime import build_potsdam_config as _build_potsdam_config

globals().update(_build_potsdam_config('pilot'))
del _build_potsdam_config
