"""
Olfactory Receptor Modeling Module (Cranial Nerve I GPCR Activation).

Simulates odorant receptor binding dynamics across eight primary olfactory
dimensions, receptor saturation kinetics, cross-adaptation, and lateral
glomerular masking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Mapping, Optional, Tuple


class OlfactoryDimension(str, Enum):
    """Primary canonical olfactory receptor dimensions."""

    WOODY = "Woody"
    LEATHER = "Leather"
    CITRUS = "Citrus"
    CAMPHORIC_HERBAL = "Camphoric/Herbal"
    PHENOLIC_MEDICINAL = "Phenolic/Medicinal"
    SWEET_GOURMAND = "Sweet/Gourmand"
    ALKYNE_HYDROCARBON = "Alkyne/Hydrocarbon"
    ANIMALIC = "Animalic"


@dataclass(frozen=True)
class OdorantProfile:
    """Primary chemico-sensory parameters for an individual aromachemical."""

    cas_number: str
    molecular_weight: float
    vapor_pressure_25c_mmhg: float
    odor_detection_threshold_ppb: float  # In air (ppb v/v)
    dimensional_affinities: Dict[OlfactoryDimension, float] = field(default_factory=dict)
    masking_power: float = 1.0  # Glomerular lateral inhibition strength [0.5, 3.0]
    saturation_constant_ppm: float = 5.0  # Concentration where saturation is half-maximal


@dataclass
class ReceptorBindingState:
    """Activation and adaptation status for a specific olfactory dimension."""

    raw_activation: float
    adapted_activation: float
    masked_activation: float
    saturation_level: float  # [0.0, 1.0]


@dataclass
class OlfactoryPerception:
    """Comprehensive perceived odor profile output by the olfactory bulb."""

    dimensional_scores: Dict[OlfactoryDimension, float]
    primary_dimension: OlfactoryDimension
    secondary_dimension: Optional[OlfactoryDimension]
    total_perceived_intensity: float  # [0.0, 100.0]
    odor_profile_description: str
    masking_interactions: List[str]
    adaptation_loss_pct: float


# Comprehensive reference database of aromachemicals across target accords
DEFAULT_ODORANT_DATABASE: Dict[str, OdorantProfile] = {
    # Alkyne & Hydrocarbon notes (e.g. Vintage Fahrenheit)
    "methyl_heptine_carbonate": OdorantProfile(
        cas_number="111-12-6",
        molecular_weight=154.21,
        vapor_pressure_25c_mmhg=0.18,
        odor_detection_threshold_ppb=0.005,  # Ultra-potent alkyne
        dimensional_affinities={
            OlfactoryDimension.ALKYNE_HYDROCARBON: 0.98,
            OlfactoryDimension.CAMPHORIC_HERBAL: 0.35,
            OlfactoryDimension.CITRUS: 0.15,
        },
        masking_power=3.0,
        saturation_constant_ppm=0.5,
    ),
    "methyl_octine_carbonate": OdorantProfile(
        cas_number="111-80-8",
        molecular_weight=168.23,
        vapor_pressure_25c_mmhg=0.08,
        odor_detection_threshold_ppb=0.003,
        dimensional_affinities={
            OlfactoryDimension.ALKYNE_HYDROCARBON: 0.98,
            OlfactoryDimension.CAMPHORIC_HERBAL: 0.30,
            OlfactoryDimension.LEATHER: 0.25,
        },
        masking_power=3.2,
        saturation_constant_ppm=0.4,
    ),
    "neofolione": OdorantProfile(
        cas_number="111-79-5",
        molecular_weight=170.25,
        vapor_pressure_25c_mmhg=0.05,
        odor_detection_threshold_ppb=0.20,
        dimensional_affinities={
            OlfactoryDimension.CAMPHORIC_HERBAL: 0.75,
            OlfactoryDimension.ALKYNE_HYDROCARBON: 0.20,
            OlfactoryDimension.CITRUS: 0.15,
        },
        masking_power=1.1,
        saturation_constant_ppm=3.0,
    ),
    # Leather & Phenolic notes (e.g. Tuscan Leather)
    "isobutyl_quinoline": OdorantProfile(
        cas_number="65442-31-1",
        molecular_weight=185.27,
        vapor_pressure_25c_mmhg=0.004,
        odor_detection_threshold_ppb=0.02,
        dimensional_affinities={
            OlfactoryDimension.LEATHER: 0.95,
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.60,
            OlfactoryDimension.ALKYNE_HYDROCARBON: 0.35,
            OlfactoryDimension.WOODY: 0.35,
        },
        masking_power=2.4,
        saturation_constant_ppm=1.0,
    ),
    "safraleine": OdorantProfile(
        cas_number="141773-73-1",
        molecular_weight=166.26,
        vapor_pressure_25c_mmhg=0.02,
        odor_detection_threshold_ppb=0.05,
        dimensional_affinities={
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.85,
            OlfactoryDimension.LEATHER: 0.70,
            OlfactoryDimension.SWEET_GOURMAND: 0.30,
        },
        masking_power=2.0,
        saturation_constant_ppm=1.5,
    ),
    "raspberry_ketone": OdorantProfile(
        cas_number="5471-51-2",
        molecular_weight=164.20,
        vapor_pressure_25c_mmhg=0.0001,
        odor_detection_threshold_ppb=0.15,
        dimensional_affinities={
            OlfactoryDimension.SWEET_GOURMAND: 0.95,
            OlfactoryDimension.CITRUS: 0.25,
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.15,
        },
        masking_power=1.4,
        saturation_constant_ppm=4.0,
    ),
    "methyl_benzoate": OdorantProfile(
        cas_number="93-58-3",
        molecular_weight=136.15,
        vapor_pressure_25c_mmhg=0.38,
        odor_detection_threshold_ppb=0.08,
        dimensional_affinities={
            OlfactoryDimension.SWEET_GOURMAND: 0.60,
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.65,
            OlfactoryDimension.ALKYNE_HYDROCARBON: 0.35,
            OlfactoryDimension.CITRUS: 0.20,
        },
        masking_power=1.8,
        saturation_constant_ppm=2.0,
    ),
    # Woody & Amber Fixatives
    "iso_e_super": OdorantProfile(
        cas_number="54464-57-2",
        molecular_weight=234.38,
        vapor_pressure_25c_mmhg=0.0018,
        odor_detection_threshold_ppb=0.50,
        dimensional_affinities={
            OlfactoryDimension.WOODY: 0.95,
            OlfactoryDimension.LEATHER: 0.20,
            OlfactoryDimension.ANIMALIC: 0.15,
        },
        masking_power=1.3,
        saturation_constant_ppm=8.0,
    ),
    "cedrol": OdorantProfile(
        cas_number="77-53-2",
        molecular_weight=222.37,
        vapor_pressure_25c_mmhg=0.0004,
        odor_detection_threshold_ppb=1.20,
        dimensional_affinities={
            OlfactoryDimension.WOODY: 0.95,
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.10,
        },
        masking_power=1.2,
        saturation_constant_ppm=6.0,
    ),
    # Citrus & Monoterpenes
    "limonene": OdorantProfile(
        cas_number="5989-27-5",
        molecular_weight=136.24,
        vapor_pressure_25c_mmhg=1.50,
        odor_detection_threshold_ppb=10.0,
        dimensional_affinities={
            OlfactoryDimension.CITRUS: 0.95,
            OlfactoryDimension.CAMPHORIC_HERBAL: 0.20,
        },
        masking_power=0.8,
        saturation_constant_ppm=15.0,
    ),
    "citral": OdorantProfile(
        cas_number="5392-40-5",
        molecular_weight=152.23,
        vapor_pressure_25c_mmhg=0.20,
        odor_detection_threshold_ppb=0.10,
        dimensional_affinities={
            OlfactoryDimension.CITRUS: 0.92,
            OlfactoryDimension.CAMPHORIC_HERBAL: 0.55,
        },
        masking_power=1.4,
        saturation_constant_ppm=3.0,
    ),
    # Camphoric / Herbal Notes
    "camphor": OdorantProfile(
        cas_number="76-22-2",
        molecular_weight=152.23,
        vapor_pressure_25c_mmhg=0.65,
        odor_detection_threshold_ppb=1.50,
        dimensional_affinities={
            OlfactoryDimension.CAMPHORIC_HERBAL: 0.95,
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.35,
        },
        masking_power=1.4,
        saturation_constant_ppm=5.0,
    ),
    "thymol": OdorantProfile(
        cas_number="89-83-8",
        molecular_weight=150.22,
        vapor_pressure_25c_mmhg=0.02,
        odor_detection_threshold_ppb=0.25,
        dimensional_affinities={
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.85,
            OlfactoryDimension.CAMPHORIC_HERBAL: 0.70,
        },
        masking_power=1.8,
        saturation_constant_ppm=2.5,
    ),
    # Animalic & Earthy Notes
    "castoreum_phenols": OdorantProfile(
        cas_number="8023-83-4",
        molecular_weight=108.14,
        vapor_pressure_25c_mmhg=0.0002,
        odor_detection_threshold_ppb=0.01,
        dimensional_affinities={
            OlfactoryDimension.ANIMALIC: 0.98,
            OlfactoryDimension.LEATHER: 0.65,
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.55,
        },
        masking_power=2.8,
        saturation_constant_ppm=0.8,
    ),
    "cypriol": OdorantProfile(
        cas_number="68916-60-9",
        molecular_weight=220.35,
        vapor_pressure_25c_mmhg=0.0008,
        odor_detection_threshold_ppb=0.08,
        dimensional_affinities={
            OlfactoryDimension.WOODY: 0.85,
            OlfactoryDimension.ANIMALIC: 0.65,
            OlfactoryDimension.LEATHER: 0.55,
            OlfactoryDimension.PHENOLIC_MEDICINAL: 0.35,
        },
        masking_power=2.2,
        saturation_constant_ppm=2.0,
    ),
}


class OlfactoryReceptorModel:
    """
    Simulates human Cranial Nerve I GPCR odorant receptor binding.

    Features:
    - Non-linear Hill saturation binding for each olfactory dimension.
    - Lateral glomerular inhibition and sensory masking.
    - Receptor cross-adaptation from prior or sustained exposure.
    """

    def __init__(self, database: Optional[Mapping[str, OdorantProfile]] = None):
        self._db: Dict[str, OdorantProfile] = dict(
            database if database is not None else DEFAULT_ODORANT_DATABASE
        )

    def register_profile(self, name: str, profile: OdorantProfile) -> None:
        """Register or override an odorant profile."""
        self._db[name.lower()] = profile

    def compute_perception(
        self,
        vapor_concentrations_ppm: Dict[str, float],
        prior_adaptation: Optional[Dict[OlfactoryDimension, float]] = None,
    ) -> OlfactoryPerception:
        """
        Evaluate perceived olfactory profile from headspace vapor concentrations.

        Args:
            vapor_concentrations_ppm: Dictionary mapping compound names to ppm concentrations.
            prior_adaptation: Optional dict of [0.0, 1.0] desensitization per dimension.

        Returns:
            OlfactoryPerception object with scores, dominant accord, and masking telemetry.
        """
        raw_dimension_flux: Dict[OlfactoryDimension, float] = {
            dim: 0.0 for dim in OlfactoryDimension
        }
        lateral_masking_pressure: Dict[OlfactoryDimension, float] = {
            dim: 0.0 for dim in OlfactoryDimension
        }

        active_compounds = 0
        masking_events: List[str] = []

        for comp_name, conc_ppm in vapor_concentrations_ppm.items():
            if conc_ppm <= 1e-12:
                continue

            comp_lower = comp_name.lower().strip()
            profile = self._db.get(comp_lower)
            if not profile:
                profile = OdorantProfile(
                    cas_number="000-00-0",
                    molecular_weight=150.0,
                    vapor_pressure_25c_mmhg=0.1,
                    odor_detection_threshold_ppb=1.0,
                    dimensional_affinities={OlfactoryDimension.WOODY: 0.5},
                    masking_power=1.0,
                    saturation_constant_ppm=5.0,
                )

            conc_ppb = conc_ppm * 1000.0

            # Odor Activity Value (OAV)
            oav = conc_ppb / max(1e-6, profile.odor_detection_threshold_ppb)
            if oav < 0.25:
                # Sub-threshold: subliminal trace only
                continue
            elif oav < 1.0:
                effective_stimulus = oav * 0.35
            else:
                # Fechner-Weber psychophysical logarithmic scaling
                effective_stimulus = 1.0 + math.log10(oav)

            active_compounds += 1

            # Hill saturation curve per compound
            saturation_factor = conc_ppm / (conc_ppm + profile.saturation_constant_ppm)
            compound_intensity = effective_stimulus * (1.0 + saturation_factor * 0.4)

            # Distribute across dimensions based on affinity vector
            for dim, affinity in profile.dimensional_affinities.items():
                flux = compound_intensity * affinity
                raw_dimension_flux[dim] += flux

                # High masking power applies lateral inhibition against competing dimensions
                if profile.masking_power > 1.3 and flux > 0.6:
                    inhibition_strength = flux * (profile.masking_power - 1.0) * 0.25
                    for target_dim in OlfactoryDimension:
                        if target_dim != dim:
                            lateral_masking_pressure[target_dim] += inhibition_strength

        # Apply Adaptation & Lateral Masking via Hill-type Competitive Inhibition
        adaptation_dict = prior_adaptation or {}
        final_scores: Dict[OlfactoryDimension, float] = {}
        total_loss_sum = 0.0

        for dim in OlfactoryDimension:
            raw = raw_dimension_flux[dim]
            adapt_loss = min(0.90, max(0.0, adaptation_dict.get(dim, 0.0)))
            adapted = raw * (1.0 - adapt_loss)

            # Soft competitive inhibition: R_eff = R_adapt / (1 + K_mask * Drag)
            mask_drag = lateral_masking_pressure[dim]
            post_mask = adapted / (1.0 + mask_drag * 0.18)

            # Psychophysical scale normalized to [0, 100]
            # S_perceived = 100 * (1 - exp(-0.35 * post_mask))
            score = 100.0 * (1.0 - math.exp(-0.35 * post_mask))
            final_scores[dim] = round(score, 2)

            if raw > 0.0:
                total_loss_sum += (raw - post_mask) / raw

        # Detect specific masking events for telemetry
        if final_scores[OlfactoryDimension.ALKYNE_HYDROCARBON] > 40.0 and raw_dimension_flux[OlfactoryDimension.CITRUS] > 0.5:
            masking_events.append("Alkyne/Hydrocarbon vapor suppressed Citrus detection")
        if final_scores[OlfactoryDimension.ANIMALIC] > 40.0 and raw_dimension_flux[OlfactoryDimension.SWEET_GOURMAND] > 0.5:
            masking_events.append("Substantive Animalic castoreum partially masked Sweet/Gourmand accord")

        # Rank dimensions
        sorted_dims = sorted(final_scores.items(), key=lambda item: item[1], reverse=True)
        primary_dim = sorted_dims[0][0]
        secondary_dim = sorted_dims[1][0] if sorted_dims[1][1] > 10.0 else None

        # Calculate overall perceived intensity [0, 100]
        total_intensity = min(100.0, sum(s**1.2 for s in final_scores.values()) ** (1.0 / 1.2))

        # Synthesize sensory description
        p_name = primary_dim.value
        if secondary_dim:
            s_name = secondary_dim.value
            description = f"Dominant {p_name} character accented with {s_name} nuances."
        else:
            description = f"Monolithic {p_name} perception."

        if final_scores[OlfactoryDimension.ALKYNE_HYDROCARBON] > 45.0:
            description += " Distinct volatile fuel/gasoline hydrocarbon signature present."
        elif final_scores[OlfactoryDimension.LEATHER] > 45.0 and final_scores[OlfactoryDimension.PHENOLIC_MEDICINAL] > 40.0:
            description += " Ashy medicinal leather profile evoking alkaloid solvent extraction."

        avg_loss_pct = round((total_loss_sum / len(OlfactoryDimension)) * 100.0, 1)

        return OlfactoryPerception(
            dimensional_scores=final_scores,
            primary_dimension=primary_dim,
            secondary_dimension=secondary_dim,
            total_perceived_intensity=round(total_intensity, 2),
            odor_profile_description=description,
            masking_interactions=masking_events,
            adaptation_loss_pct=avg_loss_pct,
        )
