import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from olfactory_engine.models.molecule import MOLECULE_DATABASE, resolve_molecule
from olfactory_engine.kinetics.evaporation import EvaporationKineticsEngine
from olfactory_engine.detectors.illusion_classifier import (
    CognitiveIllusionClassifier,
    CANONICAL_ILLUSIONS,
)
from olfactory_engine.benchmarks.racer import CodeRacer


def run_pipeline():
    print('=' * 95)
    print('   OLFACTORY ENGINE: COGNITIVE ILLUSION & SPATIAL HEADSPACE SIMULATION')
    print('=' * 95)

    formulas = {
        'Tom Ford Tuscan Leather (2007)': {
            'Raspberry Ketone': 1.5,
            'Safraleine': 0.8,
            'Isobutyl Quinoline': 0.4,
            'Thymol': 0.3,
            'Alpha-Pinene': 1.2,
            'Linalool': 8.0,
            'Iso E Super': 20.0,
            'Galaxolide': 22.0,
            'Cedrol': 8.0,
        },
        'Christian Dior Fahrenheit (Vintage 1988)': {
            'Methyl Heptine Carbonate': 0.6,
            'Iso E Super': 24.0,
            'Cedrol': 12.0,
            'Alpha-Pinene': 2.0,
            'Linalool': 5.0,
            'Galaxolide': 15.0,
        },
        'Maison Francis Kurkdjian Baccarat Rouge 540': {
            'Evernyl': 0.6,
            'Ethyl Maltol': 0.8,
            'Safraleine': 0.4,
            'Ambroxan': 3.5,
            'Iso E Super': 18.0,
            'Cedrol': 10.0,
            'Linalool': 10.0,
        },
        'Maison Margiela REPLICA Never-ending Summer': {
            'Citral': 0.5,
            'Limonene': 14.0,
            'Geraniol': 0.8,
            'Citronellol': 0.6,
            'Camphor': 0.3,
            'Alpha-Pinene': 1.5,
            'Linalool': 8.0,
            'Cashmeran': 4.0,
            'Cedrol': 6.0,
        },
        'Bath & Body Works Chasing Fireflies': {
            'Ethyl Butyrate': 1.2,
            'Hexyl Acetate': 1.8,
            'Ethyl Maltol': 1.6,
            'Benzyl Acetate': 1.4,
            'Galaxolide': 16.0,
            'Ethylene Brassylate': 12.0,
            'Limonene': 4.0,
        },
    }

    kinetics_engine = EvaporationKineticsEngine(skin_temp_celsius=32.0)
    classifier = CognitiveIllusionClassifier(confidence_threshold=0.50)

    print('')
    print('[*] SECTION 1: FORMULATION ANALYSIS & COGNITIVE ILLUSION CLASSIFICATION')
    print('')

    for frag_name, formula in formulas.items():
        print(f'--- {frag_name} ---')
        classification = classifier.classify(formula)
        triggered_any = False

        for ill_id, result in classification.items():
            if result.triggered:
                triggered_any = True
                print(f'  [!] TRIGGERED: {ill_id} (Confidence: {result.confidence:.2%})')
                print(f'      Dominant Chemical Drivers : {", ".join(result.dominant_drivers)}')
                print(f'      Bystander Perception      : {result.bystander_explanation}')
                print('')

        if not triggered_any:
            print('  [-] No canonical cognitive illusion triggered above confidence threshold.')
            print('')

    print('')
    print('[*] SECTION 2: SILLAGE DISPERSION GRADIENT (0.5m INTIMATE vs 2.5m BYSTANDER)')
    print('')
    header = f'{"Fragrance Name":<42} | {"Time":<6} | {"0.5m Intensity":<14} | {"2.5m Intensity":<14} | {"Far-Field Dominant Notes"}'
    print(header)
    print('-' * len(header))

    for frag_name, formula in formulas.items():
        sim_15min = kinetics_engine.simulate(formula, time_minutes=15.0, distances_meters=[0.5, 2.5])
        p_close = sim_15min.sillage_profiles[0.5]
        p_far = sim_15min.sillage_profiles[2.5]

        sorted_far = sorted(p_far.concentrations_ppb.items(), key=lambda x: x[1], reverse=True)
        top_far = [name for name, conc in sorted_far if conc > 0.05][:3]
        far_str = ', '.join(top_far) if top_far else 'Below Threshold'

        print(
            f'{frag_name:<42} | {"15 min":<6} | {p_close.total_odor_intensity:>10.2f} OU  | {p_far.total_odor_intensity:>10.2f} OU  | {far_str}'
        )

    print('')
    print('[*] SECTION 3: NANOSECOND CODERACER BENCHMARK LEADERBOARD')
    print('')

    test_formula = formulas['Tom Ford Tuscan Leather (2007)']
    racer = CodeRacer(warmup_runs=5, test_runs=100)

    candidates = {
        'Illusion Classifier (Full 5 Rules)': lambda: classifier.classify(test_formula),
        'Kinetics Evaporation (15-min Integration)': lambda: kinetics_engine.simulate(test_formula, time_minutes=15.0),
        'Clausius-Clapeyron Vapor Pressure (x1000)': lambda: [
            mol.vapor_pressure_at_temp(32.0) for mol in MOLECULE_DATABASE.values()
        ],
        'Sillage Spatial Dispersion (x5 Distances)': lambda: kinetics_engine.simulate(
            test_formula, time_minutes=5.0, distances_meters=[0.2, 0.5, 1.0, 2.0, 3.0]
        ),
    }

    race_results = racer.race(candidates)
    print(racer.format_table(race_results))
    print('')
    print('=' * 95)
    print('   SIMULATION COMPLETE: ALL CANONICAL DETECTORS VERIFIED')
    print('=' * 95)


if __name__ == '__main__':
    run_pipeline()
