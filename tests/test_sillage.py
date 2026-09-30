"""Unit tests for Sillage Dispersion Engine and Sillage Decoupling Phenomenon."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import unittest
from olfactory_engine.core.sillage import SillageDispersionEngine
from olfactory_engine.receptors.olfactory import OlfactoryDimension


class TestSillageDispersionEngine(unittest.TestCase):
    def setUp(self):
        self.engine = SillageDispersionEngine()

    def test_evaporation_rates(self):
        # High volatility limonene should evaporate much faster than cedrol
        rate_lim, rem_lim = self.engine.calculate_evaporation_flux("limonene", 10.0, 300.0)
        rate_ced, rem_ced = self.engine.calculate_evaporation_flux("cedrol", 10.0, 300.0)
        
        self.assertGreater(rate_lim, rate_ced * 10.0)
        self.assertLess(rem_lim, rem_ced)

    def test_sillage_decoupling_phenomenon(self):
        # Formulate a fragrance with heavy woody-animalic base and volatile citrus-herbal top
        # (similar to the Studio Ready / Diptyque / Margiela decoupling cases)
        formula_mg = {
            "limonene": 15.0,            # High volatility citrus top
            "citral": 5.0,               # High volatility camphoric-citrus
            "camphor": 4.0,              # High volatility camphoric-herbal
            "iso_e_super": 35.0,         # Heavy fixative woody base
            "cedrol": 20.0,              # Heavy fixative woody base
            "castoreum_phenols": 5.0,    # Heavy fixative animalic base
            "cypriol": 10.0,             # Heavy fixative smoky-leather base
        }

        # 10 minutes post application
        report = self.engine.simulate_decoupling(formula_mg, time_seconds=600.0)
        
        # Verify Sillage Decoupling is active
        self.assertTrue(report.is_sillage_decoupled)
        self.assertGreater(report.perceptual_divergence_index, 0.40)
        
        # Wearer skin (close sniff, r=0.05m) should register Woody or Animalic
        self.assertIn(report.wearer_dominant_accord, [OlfactoryDimension.WOODY.value, OlfactoryDimension.ANIMALIC.value])
        
        # Bystander (r=2.5m) should register Citrus or Camphoric/Herbal (the citronella candle profile!)
        self.assertIn(report.bystander_dominant_accord, [OlfactoryDimension.CITRUS.value, OlfactoryDimension.CAMPHORIC_HERBAL.value])
        
        # Verify gradient continuity
        self.assertEqual(len(report.spatial_gradient_samples), 10)
        self.assertGreater(report.spatial_gradient_samples[0].distance_meters, 0.0)


if __name__ == "__main__":
    unittest.main()
