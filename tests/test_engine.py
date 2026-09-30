"""
Comprehensive Test Suite for Olfactory Engine.
Tests molecule physical chemistry, Clausius-Clapeyron, sillage kinetics,
CodeRacer benchmark harness, and the 5 canonical cognitive illusions.
"""

import unittest
import math
from olfactory_engine.models.molecule import (
    MOLECULE_DATABASE,
    resolve_molecule,
    Molecule,
)
from olfactory_engine.kinetics.evaporation import (
    EvaporationKineticsEngine,
    EvaporationTimepoint,
)
from olfactory_engine.detectors.illusion_classifier import (
    CognitiveIllusionClassifier,
    ILLUSION_COCAINE_BRICK,
    ILLUSION_GASOLINE_PETROL,
    ILLUSION_DENTIST_OPERATORY,
    ILLUSION_CITRONELLA_CANDLE,
    ILLUSION_BATH_AND_BODY_WORKS,
)
from olfactory_engine.benchmarks.racer import CodeRacer


class TestMoleculeDatabase(unittest.TestCase):
    def test_database_integrity(self):
        """Verify all canonical molecules have physically sound properties."""
        self.assertGreaterEqual(len(MOLECULE_DATABASE), 20)
        for key, mol in MOLECULE_DATABASE.items():
            self.assertIsInstance(mol.name, str)
            self.assertGreater(len(mol.name), 0)
            self.assertGreater(mol.molecular_weight, 50.0)
            self.assertGreater(mol.vapor_pressure_25c, 0.0)
            self.assertGreater(mol.delta_h_vap, 20000.0)
            self.assertGreater(mol.odor_threshold_ppb, 0.0)
            self.assertIsInstance(mol.olfactory_notes, list)
            self.assertGreater(len(mol.olfactory_notes), 0)

    def test_molecule_resolution(self):
        """Verify case-insensitive and alias resolution."""
        self.assertIsNotNone(resolve_molecule('Methyl Benzoate'))
        self.assertIsNotNone(resolve_molecule('methyl_benzoate'))
        self.assertIsNotNone(resolve_molecule('MHC'))
        self.assertIsNotNone(resolve_molecule('folione'))
        self.assertIsNotNone(resolve_molecule('iso e super'))
        self.assertIsNotNone(resolve_molecule('veltol plus'))
        self.assertIsNotNone(resolve_molecule('pyralone'))
        self.assertIsNone(resolve_molecule('non_existent_molecule_xyz'))

    def test_clausius_clapeyron_temperature_dependence(self):
        """Verify vapor pressure strictly increases with temperature."""
        mol = MOLECULE_DATABASE['limonene']
        vp_25 = mol.vapor_pressure_at_temp(25.0)
        vp_32 = mol.vapor_pressure_at_temp(32.0)
        vp_40 = mol.vapor_pressure_at_temp(40.0)

        self.assertAlmostEqual(vp_25, mol.vapor_pressure_25c, places=4)
        self.assertGreater(vp_32, vp_25)
        self.assertGreater(vp_40, vp_32)

        # Invalid temperature handling
        with self.assertRaises(ValueError):
            mol.vapor_pressure_at_temp(-275.0)


class TestEvaporationAndSillageKinetics(unittest.TestCase):
    def setUp(self):
        self.engine = EvaporationKineticsEngine()
        self.formula = {
            'Limonene': 20.0,
            'Linalool': 20.0,
            'Iso E Super': 30.0,
            'Galaxolide': 30.0,
        }

    def test_mass_loss_monotonicity(self):
        """Verify remaining mass decreases monotonically over time."""
        res_0 = self.engine.simulate(self.formula, time_minutes=0.0)
        res_15 = self.engine.simulate(self.formula, time_minutes=15.0)
        res_60 = self.engine.simulate(self.formula, time_minutes=60.0)

        self.assertAlmostEqual(res_0.remaining_mass_mg, 100.0, delta=0.5)
        self.assertLess(res_15.remaining_mass_mg, res_0.remaining_mass_mg)
        self.assertLess(res_60.remaining_mass_mg, res_15.remaining_mass_mg)
        self.assertGreater(res_60.remaining_mass_mg, 0.0)

    def test_sillage_distance_attenuation(self):
        """Verify concentration at 2.5m is strictly lower than at 0.5m."""
        res = self.engine.simulate(self.formula, time_minutes=15.0, distances_meters=[0.5, 2.5])
        profile_intimate = res.sillage_profiles[0.5]
        profile_bystander = res.sillage_profiles[2.5]

        self.assertGreater(profile_intimate.total_odor_intensity, profile_bystander.total_odor_intensity)
        for mol_name in self.formula:
            c_close = profile_intimate.concentrations_ppb[mol_name]
            c_far = profile_bystander.concentrations_ppb[mol_name]
            self.assertGreater(c_close, c_far)


class TestCognitiveIllusionClassifier(unittest.TestCase):
    def setUp(self):
        self.classifier = CognitiveIllusionClassifier(confidence_threshold=0.50)

    def test_illusion_cocaine_brick_tuscan_leather(self):
        """Test Tom Ford Tuscan Leather raspberry-saffron-IBQ-thymol accord triggers ILLUSION_COCAINE_BRICK."""
        tuscan_leather = {
            'Raspberry Ketone': 1.5,
            'Safraleine': 0.8,
            'Isobutyl Quinoline': 0.4,
            'Thymol': 0.3,
            'Linalool': 10.0,
            'Iso E Super': 20.0,
            'Galaxolide': 25.0,
            'Cedrol': 10.0,
        }
        res = self.classifier.classify(tuscan_leather)
        match = res[ILLUSION_COCAINE_BRICK]
        self.assertTrue(match.triggered)
        self.assertGreaterEqual(match.confidence, 0.85)
        self.assertIn('Raspberry Ketone', match.dominant_drivers)
        self.assertIn('Safraleine', match.dominant_drivers)
        self.assertIn('Isobutyl Quinoline', match.dominant_drivers)
        self.assertIn('trigeminal', match.bystander_explanation.lower())

    def test_illusion_cocaine_brick_methyl_benzoate(self):
        """Test direct Methyl Benzoate narcotics biomarker triggers ILLUSION_COCAINE_BRICK."""
        direct_biomarker = {
            'Methyl Benzoate': 1.0,
            'Iso E Super': 30.0,
            'Galaxolide': 20.0,
        }
        res = self.classifier.classify(direct_biomarker)
        match = res[ILLUSION_COCAINE_BRICK]
        self.assertTrue(match.triggered)
        self.assertIn('Methyl Benzoate', match.dominant_drivers)

    def test_illusion_gasoline_petrol_vintage_fahrenheit(self):
        """Test vintage Dior Fahrenheit 1988 Methyl Heptine Carbonate overdose triggers ILLUSION_GASOLINE_PETROL."""
        vintage_fahrenheit = {
            'Methyl Heptine Carbonate': 0.6,  # 60x modern IFRA limit
            'Iso E Super': 24.0,
            'Cedrol': 12.0,
            'Alpha-Pinene': 2.0,
            'Linalool': 5.0,
            'Galaxolide': 15.0,
        }
        res = self.classifier.classify(vintage_fahrenheit)
        match = res[ILLUSION_GASOLINE_PETROL]
        self.assertTrue(match.triggered)
        self.assertGreaterEqual(match.confidence, 0.85)
        self.assertIn('Methyl Heptine Carbonate', match.dominant_drivers)
        self.assertIn('alkyne', match.bystander_explanation.lower())

    def test_illusion_gasoline_petrol_reformulated_fahrenheit_control(self):
        """Test modern IFRA-compliant Fahrenheit does NOT trigger ILLUSION_GASOLINE_PETROL."""
        modern_fahrenheit = {
            'Neofolione': 0.8,  # Alkene replacement
            'Methyl Heptine Carbonate': 0.008,  # Under 0.01% IFRA cap
            'Iso E Super': 22.0,
            'Cedrol': 12.0,
            'Linalool': 5.0,
        }
        res = self.classifier.classify(modern_fahrenheit)
        match = res[ILLUSION_GASOLINE_PETROL]
        self.assertFalse(match.triggered)
        self.assertEqual(match.confidence, 0.0)

    def test_illusion_dentist_operatory_br540(self):
        """Test MFK Baccarat Rouge 540 Evernyl-Maltol-Safraleine-Ambroxan accord triggers ILLUSION_DENTIST_OPERATORY."""
        br540 = {
            'Evernyl': 0.6,
            'Ethyl Maltol': 0.8,
            'Safraleine': 0.3,
            'Ambroxan': 3.5,
            'Iso E Super': 15.0,
            'Cedrol': 10.0,
        }
        res = self.classifier.classify(br540)
        match = res[ILLUSION_DENTIST_OPERATORY]
        self.assertTrue(match.triggered)
        self.assertGreaterEqual(match.confidence, 0.90)
        self.assertIn('Evernyl', match.dominant_drivers)
        self.assertIn('Ethyl Maltol', match.dominant_drivers)
        self.assertIn('Ambroxan', match.dominant_drivers)
        self.assertIn('dental', match.bystander_explanation.lower())

    def test_illusion_citronella_candle_never_ending_summer(self):
        """Test Never-ending Summer citrus-geraniol-pinene-camphor accord triggers ILLUSION_CITRONELLA_CANDLE."""
        never_ending_summer = {
            'Citral': 0.5,
            'Limonene': 15.0,
            'Geraniol': 0.8,
            'Citronellol': 0.6,
            'Camphor': 0.3,
            'Alpha-Pinene': 1.5,
            'Linalool': 8.0,
            'Cashmeran': 4.0,
            'Cedrol': 6.0,
        }
        res = self.classifier.classify(never_ending_summer)
        match = res[ILLUSION_CITRONELLA_CANDLE]
        self.assertTrue(match.triggered)
        self.assertGreaterEqual(match.confidence, 0.85)
        self.assertIn('Citral', match.dominant_drivers)
        self.assertIn('Limonene', match.dominant_drivers)
        self.assertIn('citronella', match.bystander_explanation.lower())

    def test_illusion_bath_and_body_works_chasing_fireflies(self):
        """Test Chasing Fireflies fruit ester-high maltol-benzyl acetate-musk triggers ILLUSION_BATH_AND_BODY_WORKS."""
        chasing_fireflies = {
            'Ethyl Butyrate': 1.2,
            'Hexyl Acetate': 1.8,
            'Ethyl Maltol': 1.5,
            'Benzyl Acetate': 1.2,
            'Galaxolide': 15.0,
            'Ethylene Brassylate': 10.0,
            'Limonene': 4.0,
        }
        res = self.classifier.classify(chasing_fireflies)
        match = res[ILLUSION_BATH_AND_BODY_WORKS]
        self.assertTrue(match.triggered)
        self.assertGreaterEqual(match.confidence, 0.85)
        self.assertIn('Aliphatic Fruit Esters', match.dominant_drivers)
        self.assertIn('High-Dose Ethyl Maltol', match.dominant_drivers)
        self.assertIn('body mist', match.bystander_explanation.lower())

    def test_negative_control_clean_cologne(self):
        """Test standard clean citrus/lavender cologne triggers no illusions."""
        clean_cologne = {
            'Limonene': 15.0,
            'Linalool': 15.0,
            'Cedrol': 5.0,
            'Galaxolide': 5.0,
        }
        res = self.classifier.classify(clean_cologne)
        for ill_id, match in res.items():
            self.assertFalse(match.triggered, f'{ill_id} should not trigger for clean cologne')


class TestCodeRacerBenchmark(unittest.TestCase):
    def test_coderacer_execution(self):
        """Verify CodeRacer measures execution and computes stats correctly."""
        racer = CodeRacer(warmup_runs=2, test_runs=10)
        candidates = {
            'FastMath': lambda: [math.sqrt(i) for i in range(100)],
            'SlowMath': lambda: [math.sqrt(i) ** 1.5 for i in range(100)],
        }
        results = racer.race(candidates)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]['rank'], 1)
        self.assertGreaterEqual(results[0]['speedup'], 1.0)
        self.assertTrue(results[0]['passed'])

        table = racer.format_table(results)
        self.assertIn('FastMath', table)
        self.assertIn('Rank', table)


if __name__ == '__main__':
    unittest.main()
