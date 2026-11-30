from .muaalem_typing import MuaalemOutput, Unit, Sifa, SingleUnit, GhunnahDurationInfo


def __getattr__(name: str):
    if name == "Muaalem":
        from .inference import Muaalem

        return Muaalem
    if name == "explain_for_terminal":
        from .explain import explain_for_terminal

        return explain_for_terminal
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Muaalem",
    "MuaalemOutput",
    "Unit",
    "Sifa",
    "SingleUnit",
    "GhunnahDurationInfo",
    "explain_for_terminal",
]
