"""Core spatial diffusion and sillage simulation engines."""

from .sillage import (
    SillageDispersionEngine,
    DiffusionPoint,
    SillageDecouplingReport,
    CompoundPhysics,
)

__all__ = [
    "SillageDispersionEngine",
    "DiffusionPoint",
    "SillageDecouplingReport",
    "CompoundPhysics",
]
