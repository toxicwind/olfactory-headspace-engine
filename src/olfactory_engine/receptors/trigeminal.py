"""
Trigeminal Receptor Modeling Module (Cranial Nerve V Somatosensory Activation).

Simulates non-olfactory somatosensory sensation in nasal mucosa mediated by
Transient Receptor Potential cation channels (TRPA1 and TRPV1), mucosal
causticity, and phantom local anesthetic illusions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class TRPChannelParameters:
    """Pharmacodynamic binding constants for TRP channels."""

    ec50_trpa1_umol: float
    hill_trpa1: float
    efficacy_trpa1: float
    ec50_trpv1_umol: float
    hill_trpv1: float
    efficacy_trpv1: float
    causticity_weight: float
    solvent_permeability_index: float  # logP / volatility factor for lipid penetration


@dataclass
class ChannelActivation:
    """Activation state of specific TRP channel sub-populations."""

    trpa1_occupancy: float
    trpv1_occupancy: float
    net_depolarization_mv: float
    desensitization_rate: float


@dataclass
class PhantomNumbingResult:
    """Metrics for mucosal anesthesia illusion (the cocaine illusion)."""

    is_active: bool
    phantom_numbing_score: float  # [0.0, 1.0]
    solvent_synergy_coefficient: float
    sensory_classification: str
    caustic_precursor_intensity: float
    ester_solvent_intensity: float
    depolarization_blockade_index: float


@dataclass
class TrigeminalResponse:
    """Comprehensive somatosensory readout from Cranial Nerve V."""

    stimulus_ppm: Dict[str, float]
    channel_activation: ChannelActivation
    pungency_index: float  # [0.0, 100.0]
    mucosal_causticity_score: float  # [0.0, 100.0]
    trigeminal_sting_intensity: float  # [0.0, 10.0]
    phantom_numbing: PhantomNumbingResult
    dominant_somatosensory_descriptor: str


# Reference database of aromachemicals with trigeminal activity
DEFAULT_TRIGEMINAL_REGISTRY: Dict[str, TRPChannelParameters] = {
    "thymol": TRPChannelParameters(
        ec50_trpa1_umol=8.5,
        hill_trpa1=1.8,
        efficacy_trpa1=0.92,
        ec50_trpv1_umol=24.0,
        hill_trpv1=1.5,
        efficacy_trpv1=0.65,
        causticity_weight=0.85,
        solvent_permeability_index=0.65,
    ),
    "safraleine": TRPChannelParameters(
        ec50_trpa1_umol=14.0,
        hill_trpa1=2.0,
        efficacy_trpa1=0.88,
        ec50_trpv1_umol=75.0,
        hill_trpv1=1.2,
        efficacy_trpv1=0.35,
        causticity_weight=0.90,
        solvent_permeability_index=0.72,
    ),
    "piperine": TRPChannelParameters(
        ec50_trpa1_umol=35.0,
        hill_trpa1=1.4,
        efficacy_trpa1=0.45,
        ec50_trpv1_umol=2.1,
        hill_trpv1=2.2,
        efficacy_trpv1=0.98,
        causticity_weight=0.78,
        solvent_permeability_index=0.55,
    ),
    "camphor": TRPChannelParameters(
        ec50_trpa1_umol=45.0,
        hill_trpa1=1.6,
        efficacy_trpa1=0.70,
        ec50_trpv1_umol=30.0,
        hill_trpv1=1.5,
        efficacy_trpv1=0.82,
        causticity_weight=0.60,
        solvent_permeability_index=0.78,
    ),
    "isobutyl_quinoline": TRPChannelParameters(
        ec50_trpa1_umol=28.0,
        hill_trpa1=1.9,
        efficacy_trpa1=0.80,
        ec50_trpv1_umol=120.0,
        hill_trpv1=1.1,
        efficacy_trpv1=0.25,
        causticity_weight=0.95,
        solvent_permeability_index=0.85,
    ),
    "methyl_benzoate": TRPChannelParameters(
        ec50_trpa1_umol=150.0,
        hill_trpa1=1.2,
        efficacy_trpa1=0.30,
        ec50_trpv1_umol=220.0,
        hill_trpv1=1.0,
        efficacy_trpv1=0.18,
        causticity_weight=0.35,
        solvent_permeability_index=0.95,  # High solvent diffusivity
    ),
    "ethyl_butyrate": TRPChannelParameters(
        ec50_trpa1_umol=320.0,
        hill_trpa1=1.0,
        efficacy_trpa1=0.15,
        ec50_trpv1_umol=500.0,
        hill_trpv1=1.0,
        efficacy_trpv1=0.08,
        causticity_weight=0.20,
        solvent_permeability_index=0.92,
    ),
    "methyl_heptine_carbonate": TRPChannelParameters(
        ec50_trpa1_umol=12.0,
        hill_trpa1=2.1,
        efficacy_trpa1=0.91,
        ec50_trpv1_umol=85.0,
        hill_trpv1=1.3,
        efficacy_trpv1=0.40,
        causticity_weight=0.88,
        solvent_permeability_index=0.80,
    ),
    "limonene": TRPChannelParameters(
        ec50_trpa1_umol=180.0,
        hill_trpa1=1.2,
        efficacy_trpa1=0.25,
        ec50_trpv1_umol=250.0,
        hill_trpv1=1.1,
        efficacy_trpv1=0.15,
        causticity_weight=0.25,
        solvent_permeability_index=0.75,
    ),
    "citral": TRPChannelParameters(
        ec50_trpa1_umol=22.0,
        hill_trpa1=1.7,
        efficacy_trpa1=0.75,
        ec50_trpv1_umol=90.0,
        hill_trpv1=1.2,
        efficacy_trpv1=0.32,
        causticity_weight=0.68,
        solvent_permeability_index=0.60,
    ),
    "iso_e_super": TRPChannelParameters(
        ec50_trpa1_umol=800.0,
        hill_trpa1=1.0,
        efficacy_trpa1=0.05,
        ec50_trpv1_umol=1200.0,
        hill_trpv1=1.0,
        efficacy_trpv1=0.02,
        causticity_weight=0.05,
        solvent_permeability_index=0.40,
    ),
    "raspberry_ketone": TRPChannelParameters(
        ec50_trpa1_umol=400.0,
        hill_trpa1=1.1,
        efficacy_trpa1=0.10,
        ec50_trpv1_umol=350.0,
        hill_trpv1=1.0,
        efficacy_trpv1=0.12,
        causticity_weight=0.15,
        solvent_permeability_index=0.50,
    ),
}


@dataclass
class TrigeminalStimulus:
    """Concentration matrix of volatile odorants entering the nasal cavity."""

    compounds_ppm: Dict[str, float] = field(default_factory=dict)

    def to_micromolar(self, air_to_mucus_partition: float = 85.0) -> Dict[str, float]:
        """Convert vapor phase concentration (ppm) to mucosal concentration (uM)."""
        # 1 ppm gas ~ 0.0409 umol/L at 25C; Henry's constant scaling to mucus layer
        micromolar = {}
        for comp, ppm in self.compounds_ppm.items():
            conc_um = ppm * 0.0409 * air_to_mucus_partition
            micromolar[comp] = max(0.0, conc_um)
        return micromolar


class TrigeminalReceptorModel:
    """
    Mathematical simulator for Cranial Nerve V stimulation.

    Models cooperative binding to TRPA1 and TRPV1, caustic epithelial shear,
    and perceptual cross-activation generating phantom numbing (local anesthesia mimicry).
    """

    def __init__(self, registry: Optional[Mapping[str, TRPChannelParameters]] = None):
        self._registry: Dict[str, TRPChannelParameters] = dict(
            registry if registry is not None else DEFAULT_TRIGEMINAL_REGISTRY
        )

    def register_compound(self, name: str, params: TRPChannelParameters) -> None:
        """Register or update compound parameters."""
        self._registry[name.lower()] = params

    @staticmethod
    def _hill_equation(concentration_um: float, ec50_um: float, hill_n: float, efficacy: float) -> float:
        """Standard Hill equation for receptor agonism."""
        if concentration_um <= 0.0:
            return 0.0
        c_n = math.pow(concentration_um, hill_n)
        ec50_n = math.pow(ec50_um, hill_n)
        return efficacy * (c_n / (c_n + ec50_n))

    def evaluate(self, stimulus: TrigeminalStimulus | Dict[str, float]) -> TrigeminalResponse:
        """
        Evaluate complete trigeminal response for an odorant vapor mixture.

        Args:
            stimulus: TrigeminalStimulus object or dict of {compound_name: ppm}.

        Returns:
            TrigeminalResponse containing channel activations, scores, and numbing prediction.
        """
        if isinstance(stimulus, dict):
            stimulus_obj = TrigeminalStimulus(compounds_ppm=stimulus)
        else:
            stimulus_obj = stimulus

        mucosal_concs = stimulus_obj.to_micromolar()

        total_trpa1_flux = 0.0
        total_trpv1_flux = 0.0
        weighted_causticity = 0.0
        total_conc = 0.0

        caustic_precursors = 0.0
        solvent_esters = 0.0

        for comp, conc_um in mucosal_concs.items():
            comp_lower = comp.lower().strip()
            params = self._registry.get(comp_lower)
            if not params:
                # Default baseline for unknown aromatic volatile
                params = TRPChannelParameters(
                    ec50_trpa1_umol=250.0,
                    hill_trpa1=1.0,
                    efficacy_trpa1=0.2,
                    ec50_trpv1_umol=400.0,
                    hill_trpv1=1.0,
                    efficacy_trpv1=0.1,
                    causticity_weight=0.2,
                    solvent_permeability_index=0.5,
                )

            act_a1 = self._hill_equation(conc_um, params.ec50_trpa1_umol, params.hill_trpa1, params.efficacy_trpa1)
            act_v1 = self._hill_equation(conc_um, params.ec50_trpv1_umol, params.hill_trpv1, params.efficacy_trpv1)

            total_trpa1_flux += act_a1
            total_trpv1_flux += act_v1

            weighted_causticity += conc_um * params.causticity_weight
            total_conc += conc_um

            # Track caustic irritants vs solvent esters for phantom numbing
            if comp_lower in {"thymol", "safraleine", "piperine", "isobutyl_quinoline", "methyl_heptine_carbonate"}:
                caustic_precursors += act_a1 * 1.2 + act_v1 * 0.8
            elif comp_lower in {"methyl_benzoate", "ethyl_butyrate", "camphor"}:
                solvent_esters += (conc_um / (conc_um + 10.0)) * params.solvent_permeability_index

        # Cooperative saturation limit for sensory neurons
        trpa1_occ = min(1.0, 1.0 - math.exp(-total_trpa1_flux))
        trpv1_occ = min(1.0, 1.0 - math.exp(-total_trpv1_flux))

        # Rest potential: -70mV; Max depolarization ~ -20mV (delta 50mV)
        net_depol = (0.65 * trpa1_occ + 0.35 * trpv1_occ) * 50.0

        # High receptor occupancy triggers rapid receptor tachyphylaxis / desensitization
        desensitization_rate = 1.0 / (1.0 + math.exp(-((total_trpa1_flux + total_trpv1_flux) - 1.8)))

        # Causticity score [0, 100]
        mucosal_causticity = 100.0 * (1.0 - math.exp(-weighted_causticity / 15.0))

        # Trigeminal sting intensity [0, 10]
        sting_intensity = min(10.0, (trpa1_occ * 6.5 + trpv1_occ * 3.5) * 10.0)

        # Trigeminal Pungency Index [0, 100]
        pungency_index = min(100.0, sting_intensity * 7.0 + mucosal_causticity * 0.3)

        # Phantom numbing model:
        # Cocaine illusion occurs when:
        # 1. Caustic / stinging precursors are present (activating TRPA1/V1, provoking mucosal irritation)
        # 2. High-volatility aromatic solvent esters (methyl benzoate, camphor, ethyl butyrate) permeate
        # 3. Receptor desensitization and calcium-mediated depolarization block emulate Nav blockade
        numbing_score = 0.0
        synergy_coeff = 0.0
        if caustic_precursors > 0.15 and solvent_esters > 0.10:
            # Multiplicative interaction between stinging irritant and high-permeability solvent
            synergy_coeff = math.sqrt(caustic_precursors * solvent_esters)
            numbing_raw = (synergy_coeff * 0.7) + (desensitization_rate * 0.3)
            numbing_score = min(1.0, max(0.0, numbing_raw))

        is_numbing_active = numbing_score >= 0.55

        if is_numbing_active:
            if numbing_score > 0.80:
                sensory_class = "Intense Localized Mucosal Anesthesia (High-Fidelity Cocaine Illusion)"
            else:
                sensory_class = "Moderate Phantom Numbing with Solvent Astringency"
        elif pungency_index > 60.0:
            sensory_class = "Caustic Trigeminal Pungency / Acrid Stinging"
        elif trpv1_occ > trpa1_occ:
            sensory_class = "Thermal Heat / Capsaicinoid Pepper Burn"
        elif trpa1_occ > 0.3:
            sensory_class = "Crisp Camphoric / Pungent Herbal Prickle"
        else:
            sensory_class = "Sub-Threshold Somatosensory Baseline"

        if pungency_index > 75.0:
            dominant_desc = "Intensely Caustic / Lacrimatory Stinging"
        elif is_numbing_active:
            dominant_desc = "Solvent-Numbing Chemical Astringency"
        elif trpa1_occ > 0.4:
            dominant_desc = "Sharp Pungent Prickle"
        elif mucosal_causticity > 40.0:
            dominant_desc = "Drying Mucosal Irritation"
        else:
            dominant_desc = "Neutral Somatosensory"

        channel_act = ChannelActivation(
            trpa1_occupancy=round(trpa1_occ, 4),
            trpv1_occupancy=round(trpv1_occ, 4),
            net_depolarization_mv=round(net_depol, 2),
            desensitization_rate=round(desensitization_rate, 4),
        )

        phantom_numbing = PhantomNumbingResult(
            is_active=is_numbing_active,
            phantom_numbing_score=round(numbing_score, 4),
            solvent_synergy_coefficient=round(synergy_coeff, 4),
            sensory_classification=sensory_class,
            caustic_precursor_intensity=round(caustic_precursors, 4),
            ester_solvent_intensity=round(solvent_esters, 4),
            depolarization_blockade_index=round(desensitization_rate, 4),
        )

        return TrigeminalResponse(
            stimulus_ppm=stimulus_obj.compounds_ppm,
            channel_activation=channel_act,
            pungency_index=round(pungency_index, 2),
            mucosal_causticity_score=round(mucosal_causticity, 2),
            trigeminal_sting_intensity=round(sting_intensity, 2),
            phantom_numbing=phantom_numbing,
            dominant_somatosensory_descriptor=dominant_desc,
        )
