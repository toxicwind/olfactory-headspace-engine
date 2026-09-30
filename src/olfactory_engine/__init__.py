"""
Olfactory Engine: Physical chemistry, cognitive illusion detection, and sillage kinetics.
"""

__version__ = "0.1.0"

from olfactory_engine.models.molecule import Molecule, MOLECULE_DATABASE, resolve_molecule
from olfactory_engine.kinetics.evaporation import EvaporationKineticsEngine, EvaporationTimepoint, SillageProfile
from olfactory_engine.detectors.illusion_classifier import (
    CognitiveIllusionClassifier,
    IllusionResult,
    ILLUSION_COCAINE_BRICK,
    ILLUSION_GASOLINE_PETROL,
    ILLUSION_DENTIST_OPERATORY,
    ILLUSION_CITRONELLA_CANDLE,
    ILLUSION_BATH_AND_BODY_WORKS,
    CANONICAL_ILLUSIONS,
)
from olfactory_engine.benchmarks.racer import CodeRacer

__all__ = [
    'Molecule',
    'MOLECULE_DATABASE',
    'resolve_molecule',
    'EvaporationKineticsEngine',
    'EvaporationTimepoint',
    'SillageProfile',
    'CognitiveIllusionClassifier',
    'IllusionResult',
    'ILLUSION_COCAINE_BRICK',
    'ILLUSION_GASOLINE_PETROL',
    'ILLUSION_DENTIST_OPERATORY',
    'ILLUSION_CITRONELLA_CANDLE',
    'ILLUSION_BATH_AND_BODY_WORKS',
    'CANONICAL_ILLUSIONS',
    'CodeRacer',
]
