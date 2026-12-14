import sys

# Avoid loading mismatched torchvision wheels unrelated to audio inference
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

# Route Hugging Face cache & default data paths to D:\mosahf versions when available
from . import data_paths  # noqa: F401
from .inference import Muaalem
from .muaalem_typing import MuaalemOutput, Unit, Sifa, SingleUnit
from .explain import explain_for_terminal


__all__ = [
    "Muaalem",
    "MuaalemOutput",
    "Unit",
    "Sifa",
    "SingleUnit",
    "explain_for_terminal",
]
