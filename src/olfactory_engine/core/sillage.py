"""
Sillage Dispersion and Spatial Decoupling Simulation Engine.

Models 3D turbulent atmospheric dispersion of multi-component fragrance
volatiles from a dermal boundary layer, spatial concentration gradients C(r, t),
and the perceptual sillage decoupling phenomenon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Mapping, Optional, Tuple

from ..receptors.olfactory import (
    DEFAULT_ODORANT_DATABASE,
    OdorantProfile,
    OlfactoryDimension,
    OlfactoryPerception,
    OlfactoryReceptorModel,
)
from ..receptors.trigeminal import (
    DEFAULT_TRIGEMINAL_REGISTRY,
    TrigeminalReceptorModel,
    TrigeminalResponse,
)


@dataclass(frozen=True)
class CompoundPhysics:
    """Physical transport and thermodynamic parameters of an individual volatile."""

    molecular_weight: float
    vapor_pressure_25c_mmhg: float
    vapor_pressure_32c_mmhg: float
    molecular_diffusivity_air_m2_s: float
    henry_volatility_k: float  # Air-skin partition coefficient


# Precomputed physical constants for target compounds
COMPOUND_PHYSICS_REGISTRY: Dict[str, CompoundPhysics] = {
    "limonene": CompoundPhysics(
        molecular_weight=136.24,
        vapor_pressure_25c_mmhg=1.50,
        vapor_pressure_32c_mmhg=2.35,
        molecular_diffusivity_air_m2_s=6.8e-6,
        henry_volatility_k=0.85,
    ),
    "alpha-pinene": CompoundPhysics(
        molecular_weight=136.23,
        vapor_pressure_25c_mmhg=4.70,
        vapor_pressure_32c_mmhg=6.90,
        molecular_diffusivity_air_m2_s=7.1e-6,
        henry_volatility_k=0.92,
    ),
    "camphor": CompoundPhysics(
        molecular_weight=152.23,
        vapor_pressure_25c_mmhg=0.65,
        vapor_pressure_32c_mmhg=1.12,
        molecular_diffusivity_air_m2_s=6.2e-6,
        henry_volatility_k=0.68,
    ),
    "methyl_benzoate": CompoundPhysics(
        molecular_weight=136.15,
        vapor_pressure_25c_mmhg=0.38,
        vapor_pressure_32c_mmhg=0.62,
        molecular_diffusivity_air_m2_s=6.9e-6,
        henry_volatility_k=0.74,
    ),
    "citral": CompoundPhysics(
        molecular_weight=152.23,
        vapor_pressure_25c_mmhg=0.20,
        vapor_pressure_32c_mmhg=0.36,
        molecular_diffusivity_air_m2_s=6.1e-6,
        henry_volatility_k=0.60,
    ),
    "methyl_heptine_carbonate": CompoundPhysics(
        molecular_weight=154.21,
        vapor_pressure_25c_mmhg=0.18,
        vapor_pressure_32c_mmhg=0.31,
        molecular_diffusivity_air_m2_s=6.0e-6,
        henry_volatility_k=0.65,
    ),
    "linalool": CompoundPhysics(
        molecular_weight=154.25,
        vapor_pressure_25c_mmhg=0.16,
        vapor_pressure_32c_mmhg=0.28,
        molecular_diffusivity_air_m2_s=5.9e-6,
        henry_volatility_k=0.55,
    ),
    "safraleine": CompoundPhysics(
        molecular_weight=166.26,
        vapor_pressure_25c_mmhg=0.02,
        vapor_pressure_32c_mmhg=0.041,
        molecular_diffusivity_air_m2_s=5.4e-6,
        henry_volatility_k=0.32,
    ),
    "thymol": CompoundPhysics(
        molecular_weight=150.22,
        vapor_pressure_25c_mmhg=0.02,
        vapor_pressure_32c_mmhg=0.038,
        molecular_diffusivity_air_m2_s=5.8e-6,
        henry_volatility_k=0.35,
    ),
    "isobutyl_quinoline": CompoundPhysics(
        molecular_weight=185.27,
        vapor_pressure_25c_mmhg=0.004,
        vapor_pressure_32c_mmhg=0.0085,
        molecular_diffusivity_air_m2_s=4.9e-6,
        henry_volatility_k=0.22,
    ),
    "iso_e_super": CompoundPhysics(
        molecular_weight=234.38,
        vapor_pressure_25c_mmhg=0.0018,
        vapor_pressure_32c_mmhg=0.0042,
        molecular_diffusivity_air_m2_s=4.1e-6,
        henry_volatility_k=0.14,
    ),
    "cypriol": CompoundPhysics(
        molecular_weight=220.35,
        vapor_pressure_25c_mmhg=0.0008,
        vapor_pressure_32c_mmhg=0.0019,
        molecular_diffusivity_air_m2_s=4.3e-6,
        henry_volatility_k=0.10,
    ),
    "cedrol": CompoundPhysics(
        molecular_weight=222.37,
        vapor_pressure_25c_mmhg=0.0004,
        vapor_pressure_32c_mmhg=0.00095,
        molecular_diffusivity_air_m2_s=4.2e-6,
        henry_volatility_k=0.08,
    ),
    "castoreum_phenols": CompoundPhysics(
        molecular_weight=108.14,
        vapor_pressure_25c_mmhg=0.0002,
        vapor_pressure_32c_mmhg=0.00052,
        molecular_diffusivity_air_m2_s=7.5e-6,
        henry_volatility_k=0.05,
    ),
    "raspberry_ketone": CompoundPhysics(
        molecular_weight=164.20,
        vapor_pressure_25c_mmhg=0.0001,
        vapor_pressure_32c_mmhg=0.00028,
        molecular_diffusivity_air_m2_s=5.5e-6,
        henry_volatility_k=0.04,
    ),
}


@dataclass
class DiffusionPoint:
    """Concentration and perceptual evaluation at a specific spatial coordinate."""

    distance_meters: float
    time_elapsed_seconds: float
    vapor_concentrations_ppm: Dict[str, float]
    olfactory_perception: OlfactoryPerception
    trigeminal_response: TrigeminalResponse
    is_detectable: bool


@dataclass
class SillageDecouplingReport:
    """Comprehensive analysis of spatial scent divergence between skin and far-field."""

    wearer_skin_perception: OlfactoryPerception
    bystander_perception: OlfactoryPerception
    decoupling_distance_meters: float
    perceptual_divergence_index: float  # [0.0, 1.0] Cosine distance between scent vectors
    wearer_dominant_accord: str
    bystander_dominant_accord: str
    is_sillage_decoupled: bool
    spatial_gradient_samples: List[DiffusionPoint]
    analysis_narrative: str


class SillageDispersionEngine:
    """
    Simulates spatial evaporation, 3D atmospheric diffusion, and sillage decoupling.

    Combines:
    1. Raoult's law and boundary layer mass-transfer evaporation on skin at 32C.
    2. Hemispherical continuous point-source Gaussian puff diffusion in room air.
    3. Cranial Nerve I and Cranial Nerve V dual sensory integration across distances.
    """

    def __init__(
        self,
        olfactory_model: Optional[OlfactoryReceptorModel] = None,
        trigeminal_model: Optional[TrigeminalReceptorModel] = None,
        turbulent_diffusivity: float = 0.008,  # m^2/s (indoor convective room mixing)
        skin_area_cm2: float = 120.0,  # e.g. neck + wrists application zone
    ):
        self.olfactory_model = olfactory_model or OlfactoryReceptorModel()
        self.trigeminal_model = trigeminal_model or TrigeminalReceptorModel()
        self.k_turb = turbulent_diffusivity
        self.skin_area_cm2 = skin_area_cm2

    def calculate_evaporation_flux(
        self,
        compound_name: str,
        initial_mass_mg: float,
        time_seconds: float,
    ) -> Tuple[float, float]:
        """
        Calculate evaporation rate (mg/s) and remaining mass (mg) at time t.

        Returns:
            Tuple of (current_emission_rate_mg_s, remaining_mass_mg).
        """
        comp_lower = compound_name.lower().strip()
        physics = COMPOUND_PHYSICS_REGISTRY.get(comp_lower)
        if not physics:
            vp_32 = 0.05
            mw = 160.0
        else:
            vp_32 = physics.vapor_pressure_32c_mmhg
            mw = physics.molecular_weight

        # Mackay evaporation mass transfer rate: k_evap ~ k * (VP * sqrt(MW))
        # Standardized: Limonene (VP=2.35, MW=136.2) has half-life ~ 900 seconds on skin
        k_base = 0.00077 / (2.35 * math.sqrt(136.2))
        k_evap = k_base * vp_32 * math.sqrt(mw)

        # Fraction remaining on skin under exponential first-order decay
        fraction_remaining = math.exp(-k_evap * time_seconds)
        current_mass_mg = initial_mass_mg * fraction_remaining

        # Instantaneous evaporation flux (mg/s)
        emission_rate_mg_s = k_evap * current_mass_mg
        return emission_rate_mg_s, current_mass_mg

    def calculate_concentration_at_distance(
        self,
        compound_name: str,
        initial_mass_mg: float,
        distance_meters: float,
        time_seconds: float,
    ) -> float:
        """
        Calculate vapor concentration in ppm at radial distance r and time t.

        Distinguishes between:
        - Near-field skin boundary layer (r <= 0.1m): driven by direct inhalation of
          the dermal lipid film microclimate, where non-volatile fixatives persist and
          saturate local olfactory GPCRs.
        - Far-field plume dispersion (r > 0.1m): driven by 3D hemispherical turbulent diffusion,
          where low-volatility fixatives drop below detection thresholds.
        """
        comp_lower = compound_name.lower().strip()
        physics = COMPOUND_PHYSICS_REGISTRY.get(comp_lower)
        mw = physics.molecular_weight if physics else 160.0
        vp_32 = physics.vapor_pressure_32c_mmhg if physics else 0.05

        emission_rate_mg_s, current_mass_mg = self.calculate_evaporation_flux(
            comp_lower, initial_mass_mg, time_seconds
        )

        if distance_meters <= 0.10:
            # Direct skin sniffing boundary layer (wrist/neck sniff)
            # High-boiling fixatives maintain persistent surface concentration
            # while volatile top notes flash off rapidly
            dist_decay = math.exp(-distance_meters / 0.035)
            if vp_32 < 0.01:
                # Heavy fixative (Iso E Super, Cedrol, Castoreum, Cypriol, IBQ)
                # Substantive dermal retention produces high local headspace presence
                ppm = (current_mass_mg / 15.0) * dist_decay * 0.85
            else:
                # Volatile top/heart notes: depleted by initial flash evaporation
                top_depletion = math.exp(-time_seconds / 400.0)
                ppm = (current_mass_mg / 25.0) * dist_decay * top_depletion * 0.25
        else:
            # 3D atmospheric turbulent dispersion from continuous surface emission
            d_eff = self.k_turb
            denom = 2.0 * math.pi * d_eff * distance_meters
            geom_factor = 1.0 / max(1e-5, denom)

            arg = distance_meters / max(1e-4, 2.0 * math.sqrt(d_eff * max(1.0, time_seconds)))
            transient_factor = math.erfc(min(5.0, arg))

            # Dilution in room air (mg/m^3)
            # Volatiles with high emission rate create significant ambient sillage
            mg_per_m3 = (emission_rate_mg_s * 0.08) * geom_factor * transient_factor
            ppm = (mg_per_m3 * 24.45) / max(1.0, mw)

        return max(0.0, ppm)

    def evaluate_spatial_point(
        self,
        composition_mg: Dict[str, float],
        distance_meters: float,
        time_seconds: float,
    ) -> DiffusionPoint:
        """Evaluate full sensory profile at a single spatial point."""
        vapor_ppm: Dict[str, float] = {}

        for comp, initial_mg in composition_mg.items():
            comp_lower = comp.lower().strip()
            conc = self.calculate_concentration_at_distance(
                comp_lower, initial_mg, distance_meters, time_seconds
            )
            vapor_ppm[comp_lower] = conc

        olf = self.olfactory_model.compute_perception(vapor_ppm)
        trig = self.trigeminal_model.evaluate(vapor_ppm)
        detectable = olf.total_perceived_intensity > 3.0

        return DiffusionPoint(
            distance_meters=round(distance_meters, 3),
            time_elapsed_seconds=round(time_seconds, 1),
            vapor_concentrations_ppm={k: round(v, 7) for k, v in vapor_ppm.items()},
            olfactory_perception=olf,
            trigeminal_response=trig,
            is_detectable=detectable,
        )

    @staticmethod
    def _cosine_distance(vec_a: Dict[OlfactoryDimension, float], vec_b: Dict[OlfactoryDimension, float]) -> float:
        """Compute cosine distance (1 - cos_sim) between two dimensional perception vectors."""
        dot = sum(vec_a.get(d, 0.0) * vec_b.get(d, 0.0) for d in OlfactoryDimension)
        norm_a = math.sqrt(sum(v**2 for v in vec_a.values()))
        norm_b = math.sqrt(sum(v**2 for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 1.0
        similarity = dot / (norm_a * norm_b)
        return max(0.0, min(1.0, 1.0 - similarity))

    def simulate_decoupling(
        self,
        composition_mg: Dict[str, float],
        time_seconds: float = 600.0,  # 10 minutes post-application
        distances: Optional[List[float]] = None,
    ) -> SillageDecouplingReport:
        """
        Simulate the Sillage Decoupling Phenomenon across space.

        Demonstrates how a fragrance profile diverges between skin (r=0.05m)
        and bystander distance (r=2.5m).
        """
        sample_distances = distances or [0.05, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

        samples: List[DiffusionPoint] = [
            self.evaluate_spatial_point(composition_mg, r, time_seconds) for r in sample_distances
        ]

        wearer_point = samples[0]  # r = 0.05m
        bystander_point = next((s for s in samples if s.distance_meters >= 2.0 and s.is_detectable), samples[-1])

        wearer_olf = wearer_point.olfactory_perception
        bystander_olf = bystander_point.olfactory_perception

        divergence = self._cosine_distance(wearer_olf.dimensional_scores, bystander_olf.dimensional_scores)

        # Detect transition distance where dominant dimension shifts
        wearer_dom = wearer_olf.primary_dimension
        decoupling_dist = 0.0
        for s in samples:
            if s.is_detectable and s.olfactory_perception.primary_dimension != wearer_dom:
                decoupling_dist = s.distance_meters
                break

        is_decoupled = (wearer_olf.primary_dimension != bystander_olf.primary_dimension) or (divergence > 0.40)

        w_desc = wearer_olf.primary_dimension.value
        b_desc = bystander_olf.primary_dimension.value

        narrative = (
            f"At skin boundary (r={wearer_point.distance_meters}m), the perceived scent is dominated by "
            f"'{w_desc}' (score {wearer_olf.dimensional_scores[wearer_olf.primary_dimension]}). "
            f"At bystander distance (r={bystander_point.distance_meters}m), heavy fixative molecules fail "
            f"to maintain supra-threshold concentrations, while high-diffusivity top notes remain above ODT, "
            f"shifting the dominant perception to '{b_desc}' (score {bystander_olf.dimensional_scores[bystander_olf.primary_dimension]}). "
            f"Divergence index: {round(divergence, 3)}. Sillage decoupling is {'ACTIVE' if is_decoupled else 'INACTIVE'}."
        )

        return SillageDecouplingReport(
            wearer_skin_perception=wearer_olf,
            bystander_perception=bystander_olf,
            decoupling_distance_meters=decoupling_dist,
            perceptual_divergence_index=round(divergence, 3),
            wearer_dominant_accord=w_desc,
            bystander_dominant_accord=b_desc,
            is_sillage_decoupled=is_decoupled,
            spatial_gradient_samples=samples,
            analysis_narrative=narrative,
        )
