# Olfactory Headspace Engine (2026)

> **Status (2026-09-30 audit):** 21/21 tests pass in a clean venv (`pip install -e .`); `examples/run_simulation.py` runs end-to-end. Secret scan clean.

A production-grade Python framework for thermodynamic evaporation kinetics, Cranial Nerve V (trigeminal) and Cranial Nerve I (olfactory) chemoreception simulation, spatial sillage dispersion, and cognitive olfactory illusion classification.

## Overview

The Olfactory Headspace Engine bridges the gap between molecular volatile organic compound (VOC) emissions from human skin and higher-order human perceptual misattributions (cognitive illusions).

It models:
1. **Thermodynamic Evaporation Kinetics**: Temperature-dependent vapor pressure scaling (Clausius-Clapeyron equation from 25 C to 32 C skin temperature) and multi-component Langmuir-Knudsen diffusion.
2. **Spatial Sillage Dispersion**: Hemispherical atmospheric dispersion modeling the physical decoupling between intimate skin perception (r = 0.05m) and far-field bystander perception (r = 2.5m).
3. **Trigeminal Somatosensory Agonism**: Cranial Nerve V stimulation via TRPA1 and TRPV1 channel binding, predicting mucosal astringency and phantom chemical numbing.
4. **Cognitive Illusion Classification**: Algorithmic classification of the 5 canonical sensory illusions:
   - `ILLUSION_COCAINE_BRICK`: Tom Ford Tuscan Leather profile (Methyl Benzoate / Raspberry Ketone + Safraleine + Isobutyl Quinoline + Thymol).
   - `ILLUSION_GASOLINE_PETROL`: Christian Dior Fahrenheit (Vintage 1988) profile (Methyl Heptine Carbonate / Alkyne triple-bond overdose + Iso E Super).
   - `ILLUSION_DENTIST_OPERATORY`: Maison Francis Kurkdjian Baccarat Rouge 540 profile (Evernyl + Ethyl Maltol + Safraleine + Ambroxan).
   - `ILLUSION_CITRONELLA_CANDLE`: Maison Margiela REPLICA Never-ending Summer / Diptyque profile (Citral + Limonene + Geraniol/Citronellol + Camphor/Thyme/Pinene).
   - `ILLUSION_BATH_AND_BODY_WORKS`: Bath & Body Works Chasing Fireflies profile (Short-chain aliphatic fruit esters + high-dose Ethyl Maltol + Benzyl Acetate + hollow linear musks).
5. **Nanosecond CodeRacer**: Sub-millisecond benchmarking harness with garbage collection isolation for evaluating high-throughput formulation pipelines.

## Project Structure

```
olfactory_headspace_engine_2026/
├── pyproject.toml                         # Modern PEP 517/518 build configuration
├── README.md                              # Technical architectural documentation
├── examples/
│   └── run_simulation.py                  # End-to-end CLI demonstration runner
├── src/
│   └── olfactory_engine/
│       ├── __init__.py                    # Public API exports
│       ├── models/
│       │   ├── __init__.py
│       │   └── molecule.py                # 27+ curated aromachemicals, Molecule dataclass
│       ├── kinetics/
│       │   ├── __init__.py
│       │   └── evaporation.py             # Langmuir-Knudsen evaporation & Clausius-Clapeyron
│       ├── core/
│       │   ├── __init__.py
│       │   └── sillage.py                 # Spatial plume dispersion & sillage decoupling
│       ├── receptors/
│       │   ├── __init__.py
│       │   ├── olfactory.py               # Cranial Nerve I GPCR vectors & lateral masking
│       │   └── trigeminal.py              # Cranial Nerve V TRPA1/V1 causticity & phantom numbing
│       ├── detectors/
│       │   ├── __init__.py
│       │   └── illusion_classifier.py     # CognitiveIllusionClassifier (5 canonical rules)
│       └── benchmarks/
│           ├── __init__.py
│           └── racer.py                   # GC-isolated nanosecond CodeRacer benchmark
└── tests/
    ├── __init__.py
    ├── test_engine.py                     # Physics, kinetics, and illusion unit tests
    ├── test_receptors.py                  # Olfactory and trigeminal receptor unit tests
    └── test_sillage.py                    # Spatial plume and decoupling unit tests
```

## Physical Chemistry & Formulation Principles

### 1. Temperature-Dependent Vapor Pressure (Clausius-Clapeyron)
The saturation vapor pressure of each volatile constituent at skin surface temperature (305.15 K / 32 C) is calculated from baseline values at 298.15 K (25 C):

P(T_2) = P(T_1) * exp( - (Delta H_vap / R) * (1 / T_2 - 1 / T_1) )

### 2. Multi-Component Evaporation (Raoult's Law & Langmuir Diffusion)
Liquid-phase mole fractions x_i determine partial vapor pressures in the immediate boundary layer:

p_i = x_i * P_i_star(T_skin)

Mass loss over time is integrated numerically:

dm_i / dt = - k_evap * p_i * sqrt(M_i)

### 3. Spatial Sillage Decoupling
At distance r from the cutaneous emission source, spatial concentration decays through atmospheric diffusion and molecular weight dispersion:

C_i(r) = Emission_i(t) * (sqrt(150 / M_i) / (1 + (r / r_0)^2)) * exp(- alpha * r)

This explains why bystanders at r = 2.5m perceive sharp, volatile monoterpenes (citronella candle, gasoline) while the wearer at r = 0.05m perceives heavy balsamic woods, castoreum, and vanilla fixatives.

## Installation

```bash
cd olfactory-headspace-engine
pip install -e .
```

## Usage

### Running the Complete Simulation CLI

```bash
PYTHONPATH=src python3 examples/run_simulation.py
```

### Running the Test Suite

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py'
```

All 21 test cases execute in sub-0.03 seconds with zero external network dependencies.
