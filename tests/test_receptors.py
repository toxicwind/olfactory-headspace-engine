"""Unit tests for Trigeminal and Olfactory receptor modules."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import unittest
from olfactory_engine.receptors.trigeminal import (
    TrigeminalReceptorModel,
    TrigeminalStimulus,
)
from olfactory_engine.receptors.olfactory import (
    OlfactoryReceptorModel,
    OlfactoryDimension,
)


class TestTrigeminalReceptorModel(unittest.TestCase):
    def setUp(self):
        self.model = TrigeminalReceptorModel()

    def test_baseline_and_sting(self):
        # High concentration of pungent thymol and safraleine
        stimulus = {"thymol": 2.5, "safraleine": 3.0}
        resp = self.model.evaluate(stimulus)
        
        self.assertGreater(resp.channel_activation.trpa1_occupancy, 0.5)
        self.assertGreater(resp.trigeminal_sting_intensity, 4.0)
        self.assertGreater(resp.mucosal_causticity_score, 20.0)

    def test_phantom_numbing_cocaine_illusion(self):
        # Cocaine illusion accord: Caustic TRP agonists + High-permeability solvent ester
        stimulus = {
            "safraleine": 2.5,       # Pungent medicinal saffron / caustic
            "thymol": 1.8,           # Strong TRPA1 / TRPV1
            "isobutyl_quinoline": 1.2, # Caustic leather astringent
            "methyl_benzoate": 4.5,  # Sweet solvent ester (cocaine canine marker)
            "camphor": 1.5,          # Penetrating camphoric volatile
        }
        resp = self.model.evaluate(stimulus)
        
        # Verify that phantom numbing triggers
        self.assertTrue(resp.phantom_numbing.is_active)
        self.assertGreaterEqual(resp.phantom_numbing.phantom_numbing_score, 0.55)
        self.assertIn("Numbing", resp.phantom_numbing.sensory_classification)
        self.assertGreater(resp.phantom_numbing.solvent_synergy_coefficient, 0.4)

    def test_negative_phantom_numbing_pure_citrus(self):
        # Pure citrus with low causticity should NOT trigger phantom numbing
        stimulus = {"limonene": 10.0, "citral": 1.0}
        resp = self.model.evaluate(stimulus)
        self.assertFalse(resp.phantom_numbing.is_active)
        self.assertLess(resp.phantom_numbing.phantom_numbing_score, 0.55)


class TestOlfactoryReceptorModel(unittest.TestCase):
    def setUp(self):
        self.model = OlfactoryReceptorModel()

    def test_alkyne_gasoline_accord_fahrenheit(self):
        # Vintage Fahrenheit overdose: High MHC + Iso E Super
        stimulus = {
            "methyl_heptine_carbonate": 0.8,
            "iso_e_super": 5.0,
            "limonene": 2.0,
        }
        perc = self.model.compute_perception(stimulus)
        
        # Alkyne / Hydrocarbon must be primary or high
        self.assertEqual(perc.primary_dimension, OlfactoryDimension.ALKYNE_HYDROCARBON)
        self.assertGreater(perc.dimensional_scores[OlfactoryDimension.ALKYNE_HYDROCARBON], 60.0)
        self.assertIn("gasoline", perc.odor_profile_description.lower())
        # Masking interaction should record suppression of citrus
        self.assertTrue(any("Alkyne" in event for event in perc.masking_interactions))

    def test_leather_and_cross_adaptation(self):
        stimulus = {"isobutyl_quinoline": 2.0, "safraleine": 1.5}
        # Pre-adapted to Leather
        perc_unadapted = self.model.compute_perception(stimulus)
        perc_adapted = self.model.compute_perception(
            stimulus, prior_adaptation={OlfactoryDimension.LEATHER: 0.65}
        )
        
        score_un = perc_unadapted.dimensional_scores[OlfactoryDimension.LEATHER]
        score_ad = perc_adapted.dimensional_scores[OlfactoryDimension.LEATHER]
        self.assertLess(score_ad, score_un)


if __name__ == "__main__":
    unittest.main()
