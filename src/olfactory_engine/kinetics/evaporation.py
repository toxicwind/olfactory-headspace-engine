"""
Thermodynamic evaporation kinetics and spatial sillage dispersion modeling.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import math
from olfactory_engine.models.molecule import Molecule, resolve_molecule, MOLECULE_DATABASE


@dataclass
class SillageProfile:
    distance_meters: float
    concentrations_ppb: Dict[str, float]
    perceptible_molecules: List[str]
    total_odor_intensity: float


@dataclass
class EvaporationTimepoint:
    time_minutes: float
    remaining_mass_mg: float
    fraction_remaining: float
    emission_rates_ug_min: Dict[str, float]
    headspace_mole_fractions: Dict[str, float]
    sillage_profiles: Dict[float, SillageProfile]


class EvaporationKineticsEngine:
    """
    Models multi-component non-ideal evaporation from human skin (32 C)
    and spatial dispersion into ambient sillage fields.
    """

    def __init__(
        self,
        skin_temp_celsius: float = 32.0,
        convection_coefficient_k: float = 0.005,
        reference_dispersion_r0: float = 0.4,
        atmospheric_attenuation_alpha: float = 0.15,
    ):
        self.skin_temp_celsius = skin_temp_celsius
        self.k = convection_coefficient_k
        self.r0 = reference_dispersion_r0
        self.alpha = atmospheric_attenuation_alpha

    def simulate(
        self,
        formula: Dict[str, float],
        initial_mass_mg: float = 100.0,
        time_minutes: float = 15.0,
        distances_meters: Optional[List[float]] = None,
    ) -> EvaporationTimepoint:
        """
        Simulates evaporation kinetics up to time_minutes and computes
        sillage concentration fields at specified distances.
        """
        if distances_meters is None:
            distances_meters = [0.5, 2.5]

        # Resolve molecules
        resolved_molecules: Dict[str, Molecule] = {}
        initial_weights: Dict[str, float] = {}

        total_input_weight = sum(formula.values())
        if total_input_weight <= 0:
            raise ValueError("Total formula weight must be strictly positive.")

        for raw_name, conc in formula.items():
            if conc <= 0:
                continue
            mol = resolve_molecule(raw_name)
            if mol is None:
                # Synthesize fallback pseudo-molecule if unrecognized
                canonical_name = raw_name.lower().replace(' ', '_')
                mol = Molecule(
                    name=raw_name,
                    cas_number='UNKNOWN',
                    molecular_weight=180.0,
                    vapor_pressure_25c=0.01,
                    delta_h_vap=55000.0,
                    odor_threshold_ppb=5.0,
                    olfactory_notes=['generic aroma'],
                    chemical_class='Organic Compound',
                )
            resolved_molecules[mol.name] = mol
            initial_weights[mol.name] = (conc / total_input_weight) * initial_mass_mg

        # Integrate differential evaporation over time steps
        current_masses = dict(initial_weights)
        dt_min = 0.5
        steps = max(1, int(time_minutes / dt_min))

        for _ in range(steps):
            # Compute current mole numbers
            moles = {
                name: current_masses[name] / resolved_molecules[name].molecular_weight
                for name in current_masses
            }
            total_moles = sum(moles.values())
            if total_moles <= 1e-9:
                break

            for name, mol in resolved_molecules.items():
                x_i = moles[name] / total_moles
                # Raoult's law partial pressure at skin temperature
                p_pure_skin = mol.vapor_pressure_at_temp(self.skin_temp_celsius)
                p_partial = x_i * p_pure_skin  # mmHg

                # Evaporation rate: dm_i/dt ~ k * P_i * sqrt(MW_i) (Langmuir-Knudsen relation)
                dm_dt = self.k * p_partial * math.sqrt(mol.molecular_weight) * dt_min
                current_masses[name] = max(0.0, current_masses[name] - dm_dt)

        remaining_total_mg = sum(current_masses.values())
        fraction_remaining = remaining_total_mg / initial_mass_mg

        # Instantaneous emission rate at snapshot time (ug/min)
        moles_final = {
            name: current_masses[name] / resolved_molecules[name].molecular_weight
            for name in current_masses
        }
        total_moles_final = max(1e-9, sum(moles_final.values()))

        emission_rates_ug_min: Dict[str, float] = {}
        headspace_mole_fractions: Dict[str, float] = {}
        total_vapor_flux = 0.0

        for name, mol in resolved_molecules.items():
            x_i = moles_final[name] / total_moles_final
            p_pure_skin = mol.vapor_pressure_at_temp(self.skin_temp_celsius)
            p_partial = x_i * p_pure_skin
            rate_ug_min = self.k * p_partial * math.sqrt(mol.molecular_weight) * 1000.0
            emission_rates_ug_min[name] = rate_ug_min
            total_vapor_flux += rate_ug_min

        for name in emission_rates_ug_min:
            headspace_mole_fractions[name] = (
                (emission_rates_ug_min[name] / total_vapor_flux)
                if total_vapor_flux > 0
                else 0.0
            )

        # Sillage spatial dispersion model
        sillage_profiles: Dict[float, SillageProfile] = {}
        for r in distances_meters:
            conc_ppb_dict: Dict[str, float] = {}
            perceptible: List[str] = []
            total_intensity = 0.0

            # Spatial attenuation factor: G(r) = (1 / (1 + (r/r0)^2)) * exp(-alpha * r)
            dispersion_factor = (1.0 / (1.0 + (r / self.r0) ** 2)) * math.exp(
                -self.alpha * r
            )

            for name, mol in resolved_molecules.items():
                emission = emission_rates_ug_min[name]
                # Molecular diffusivity scales roughly with 1 / sqrt(MW)
                diffusivity_factor = math.sqrt(150.0 / mol.molecular_weight)
                conc_ppb = emission * dispersion_factor * diffusivity_factor * 1.8

                conc_ppb_dict[name] = conc_ppb
                # Intensity in Odor Units: Conc / Odor Threshold
                odor_units = conc_ppb / max(0.01, mol.odor_threshold_ppb)
                if odor_units >= 1.0:
                    perceptible.append(name)
                total_intensity += odor_units

            sillage_profiles[r] = SillageProfile(
                distance_meters=r,
                concentrations_ppb=conc_ppb_dict,
                perceptible_molecules=perceptible,
                total_odor_intensity=total_intensity,
            )

        return EvaporationTimepoint(
            time_minutes=time_minutes,
            remaining_mass_mg=remaining_total_mg,
            fraction_remaining=fraction_remaining,
            emission_rates_ug_min=emission_rates_ug_min,
            headspace_mole_fractions=headspace_mole_fractions,
            sillage_profiles=sillage_profiles,
        )
