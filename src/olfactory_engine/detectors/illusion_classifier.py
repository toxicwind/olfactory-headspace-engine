"""
Cognitive Illusion Classifier for detecting olfactory perceptual misattributions.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from olfactory_engine.models.molecule import resolve_molecule, Molecule


ILLUSION_COCAINE_BRICK = "ILLUSION_COCAINE_BRICK"
ILLUSION_GASOLINE_PETROL = "ILLUSION_GASOLINE_PETROL"
ILLUSION_DENTIST_OPERATORY = "ILLUSION_DENTIST_OPERATORY"
ILLUSION_CITRONELLA_CANDLE = "ILLUSION_CITRONELLA_CANDLE"
ILLUSION_BATH_AND_BODY_WORKS = "ILLUSION_BATH_AND_BODY_WORKS"

CANONICAL_ILLUSIONS = [
    ILLUSION_COCAINE_BRICK,
    ILLUSION_GASOLINE_PETROL,
    ILLUSION_DENTIST_OPERATORY,
    ILLUSION_CITRONELLA_CANDLE,
    ILLUSION_BATH_AND_BODY_WORKS,
]


@dataclass
class IllusionResult:
    illusion_id: str
    triggered: bool
    confidence: float
    dominant_drivers: List[str]
    bystander_explanation: str
    threshold_metrics: Dict[str, Any]


class CognitiveIllusionClassifier:
    """
    Classifies whether an aromachemical formulation or headspace concentration
    triggers any of the 5 canonical cognitive illusions.
    """

    def __init__(self, confidence_threshold: float = 0.50):
        self.confidence_threshold = confidence_threshold

    def _normalize_formula(self, formula: Dict[str, float]) -> Dict[str, float]:
        """Normalizes input keys to canonical molecule names and aggregates concentrations."""
        norm: Dict[str, float] = {}
        for k, v in formula.items():
            if v <= 0:
                continue
            mol = resolve_molecule(k)
            canonical_name = mol.name if mol else k.strip().lower()
            norm[canonical_name] = norm.get(canonical_name, 0.0) + float(v)
        return norm

    def classify(self, formula: Dict[str, float]) -> Dict[str, IllusionResult]:
        """
        Evaluates formula against all 5 canonical cognitive illusion paradigms.
        """
        norm = self._normalize_formula(formula)
        total_conc = sum(norm.values())
        if total_conc <= 0:
            return {
                ill_id: IllusionResult(
                    illusion_id=ill_id,
                    triggered=False,
                    confidence=0.0,
                    dominant_drivers=[],
                    bystander_explanation="Formula contains zero active concentration.",
                    threshold_metrics={},
                )
                for ill_id in CANONICAL_ILLUSIONS
            }

        # Percentage fractions (0 to 100)
        pct = {k: (v / total_conc) * 100.0 for k, v in norm.items()}

        results: Dict[str, IllusionResult] = {}
        results[ILLUSION_COCAINE_BRICK] = self._evaluate_cocaine_brick(norm, pct)
        results[ILLUSION_GASOLINE_PETROL] = self._evaluate_gasoline_petrol(norm, pct)
        results[ILLUSION_DENTIST_OPERATORY] = self._evaluate_dentist_operatory(norm, pct)
        results[ILLUSION_CITRONELLA_CANDLE] = self._evaluate_citronella_candle(norm, pct)
        results[ILLUSION_BATH_AND_BODY_WORKS] = self._evaluate_bath_and_body_works(norm, pct)

        return results

    def _evaluate_cocaine_brick(self, norm: Dict[str, float], pct: Dict[str, float]) -> IllusionResult:
        drivers: List[str] = []
        confidence = 0.0

        mb = pct.get("Methyl Benzoate", 0.0)
        rk = pct.get("Raspberry Ketone", 0.0)
        saf = pct.get("Safraleine", 0.0)
        ibq = pct.get("Isobutyl Quinoline", 0.0)
        thy = pct.get("Thymol", 0.0)
        pin = pct.get("Alpha-Pinene", 0.0)

        # Trigeminal presence
        trig_active = (thy > 0.01) or (saf > 0.01) or (pin > 0.05) or (ibq > 0.01)

        if mb >= 0.05:
            # Direct chemical biomarker path (methyl benzoate from cocaine hydrolysis)
            drivers.append("Methyl Benzoate")
            confidence = min(0.98, 0.70 + (mb * 0.15))
        elif rk >= 0.01 and saf >= 0.01 and ibq >= 0.005 and (thy >= 0.005 or trig_active):
            # Synthetic accord path (Tom Ford Tuscan Leather construct)
            drivers.extend(["Raspberry Ketone", "Safraleine", "Isobutyl Quinoline"])
            if thy >= 0.005:
                drivers.append("Thymol")
            confidence = 0.88
            if trig_active:
                confidence += 0.07

        triggered = confidence >= self.confidence_threshold
        explanation = (
            "Bystanders perceive the sharp, chemical-sweet ester profile of Methyl Benzoate "
            "(the primary volatile biomarker detected by canine narcotics units) or the collision of "
            "synthetic Raspberry Ketone with bitter Safraleine and Isobutyl Quinoline. Mucosal "
            "trigeminal stimulation (TRPA1/TRPV1) creates an astringent, phantom-numbing sensory illusion."
            if triggered
            else "Sub-threshold cocaine-brick marker presence; insufficient ester-quinoline trigeminal overlap."
        )

        return IllusionResult(
            illusion_id=ILLUSION_COCAINE_BRICK,
            triggered=triggered,
            confidence=round(confidence, 4),
            dominant_drivers=drivers,
            bystander_explanation=explanation,
            threshold_metrics={"methyl_benzoate_pct": mb, "accord_complete": len(drivers) >= 3},
        )

    def _evaluate_gasoline_petrol(self, norm: Dict[str, float], pct: Dict[str, float]) -> IllusionResult:
        drivers: List[str] = []
        confidence = 0.0

        mhc = pct.get("Methyl Heptine Carbonate", 0.0)
        moc = pct.get("Methyl Octine Carbonate", 0.0)
        ies = pct.get("Iso E Super", 0.0)
        ced = pct.get("Cedrol", 0.0) + pct.get("Cedarwood", 0.0)

        alkyne_conc = mhc + moc
        has_woody_base = ies >= 5.0 or ced >= 1.0

        if alkyne_conc >= 0.03:
            if mhc > 0:
                drivers.append("Methyl Heptine Carbonate")
            if moc > 0:
                drivers.append("Methyl Octine Carbonate")
            if ies >= 5.0:
                drivers.append("Iso E Super")

            # Vintage Fahrenheit overdose benchmark (~0.3% - 0.6% MHC + 20%+ IES)
            base_score = 0.70 + min(0.20, (alkyne_conc / 0.5) * 0.20)
            if has_woody_base:
                base_score += 0.08
            confidence = min(0.99, base_score)

        triggered = confidence >= self.confidence_threshold
        explanation = (
            "Bystanders perceive the volatile sp-hybridized alkyne triple bond in Methyl Heptine/Octine Carbonate "
            "as piercing, acrid, and metallic. When elevated by massive Iso E Super diffusion and cedar woods, "
            "the olfactory bulb integrates the unburned alkyne vapor as automotive fuel, lawnmower exhaust, and raw petrol."
            if triggered
            else "No significant acetylenic ester overdose detected; hydrocarbon petrol signature absent."
        )

        return IllusionResult(
            illusion_id=ILLUSION_GASOLINE_PETROL,
            triggered=triggered,
            confidence=round(confidence, 4),
            dominant_drivers=drivers,
            bystander_explanation=explanation,
            threshold_metrics={"alkyne_conc_pct": alkyne_conc, "iso_e_super_pct": ies},
        )

    def _evaluate_dentist_operatory(self, norm: Dict[str, float], pct: Dict[str, float]) -> IllusionResult:
        drivers: List[str] = []
        confidence = 0.0

        eve = pct.get("Evernyl", 0.0)
        em = pct.get("Ethyl Maltol", 0.0)
        saf = pct.get("Safraleine", 0.0)
        amb = pct.get("Ambroxan", 0.0)

        # Baccarat Rouge 540 clinic trigger: Evernyl + Ethyl Maltol + Safraleine/Saffron + Ambroxan
        has_eve = eve >= 0.02
        has_em = em >= 0.05
        has_saf = saf >= 0.01
        has_amb = amb >= 0.05

        match_count = sum([has_eve, has_em, has_saf, has_amb])
        if match_count >= 3:
            if has_eve: drivers.append("Evernyl")
            if has_em: drivers.append("Ethyl Maltol")
            if has_saf: drivers.append("Safraleine")
            if has_amb: drivers.append("Ambroxan")

            confidence = 0.65 + (match_count * 0.08)
            if match_count == 4:
                confidence = 0.96

        triggered = confidence >= self.confidence_threshold
        explanation = (
            "Bystanders perceive the chlorinated phenolic character of Evernyl and medicinal Safraleine "
            "clashing with caramelized Ethyl Maltol over mineral Ambroxan. The olfactory system collapses the "
            "unresolved ambergris-gourmand tension into sterile dental autoclaves, acrylic fillings, and latex gloves."
            if triggered
            else "Insufficient Evernyl-Maltol-Ambroxan matrix to trigger dental operatory misattribution."
        )

        return IllusionResult(
            illusion_id=ILLUSION_DENTIST_OPERATORY,
            triggered=triggered,
            confidence=round(confidence, 4),
            dominant_drivers=drivers,
            bystander_explanation=explanation,
            threshold_metrics={"evernyl_pct": eve, "ethyl_maltol_pct": em, "ambroxan_pct": amb},
        )

    def _evaluate_citronella_candle(self, norm: Dict[str, float], pct: Dict[str, float]) -> IllusionResult:
        drivers: List[str] = []
        confidence = 0.0

        cit = pct.get("Citral", 0.0)
        lim = pct.get("Limonene", 0.0)
        ger_cit = pct.get("Geraniol", 0.0) + pct.get("Citronellol", 0.0)
        herbal_camphor = (
            pct.get("Camphor", 0.0)
            + pct.get("Thymol", 0.0)
            + pct.get("Alpha-Pinene", 0.0)
        )

        has_cit = cit >= 0.02
        has_lim = lim >= 0.10
        has_ger_cit = ger_cit >= 0.02
        has_herbal = herbal_camphor >= 0.02

        match_count = sum([has_cit, has_lim, has_ger_cit, has_herbal])
        if match_count >= 3:
            if has_cit: drivers.append("Citral")
            if has_lim: drivers.append("Limonene")
            if has_ger_cit: drivers.append("Geraniol/Citronellol")
            if has_herbal: drivers.append("Camphor/Thymol/Pinene")

            confidence = 0.60 + (match_count * 0.09)
            if match_count == 4:
                confidence = 0.94

        triggered = confidence >= self.confidence_threshold
        explanation = (
            "Bystanders perceive the high-vapor monoterpene aldehydes (Citral) and alcohols (Geraniol/Citronellol) "
            "binding with pungent pinene or camphor. The resulting sillage mimics the volatile chromatographic "
            "fingerprint of Cymbopogon winterianus (citronella grass), triggering an outdoor mosquito candle anchor."
            if triggered
            else "Absence of synergistic citral-geraniol-camphor repellent accord."
        )

        return IllusionResult(
            illusion_id=ILLUSION_CITRONELLA_CANDLE,
            triggered=triggered,
            confidence=round(confidence, 4),
            dominant_drivers=drivers,
            bystander_explanation=explanation,
            threshold_metrics={"citral_pct": cit, "limonene_pct": lim, "geraniol_citronellol_pct": ger_cit},
        )

    def _evaluate_bath_and_body_works(self, norm: Dict[str, float], pct: Dict[str, float]) -> IllusionResult:
        drivers: List[str] = []
        confidence = 0.0

        fruit_esters = pct.get("Ethyl Butyrate", 0.0) + pct.get("Hexyl Acetate", 0.0)
        em = pct.get("Ethyl Maltol", 0.0)
        ba = pct.get("Benzyl Acetate", 0.0)
        hollow_musks = pct.get("Galaxolide", 0.0) + pct.get("Ethylene Brassylate", 0.0)

        has_esters = fruit_esters >= 0.10
        has_high_em = em >= 0.30
        has_ba = ba >= 0.10
        has_musks = hollow_musks >= 3.0

        match_count = sum([has_esters, has_high_em, has_ba, has_musks])
        if match_count >= 3:
            if has_esters: drivers.append("Aliphatic Fruit Esters")
            if has_high_em: drivers.append("High-Dose Ethyl Maltol")
            if has_ba: drivers.append("Benzyl Acetate")
            if has_musks: drivers.append("Polycyclic/Macrocyclic Musks")

            confidence = 0.62 + (match_count * 0.08)
            if match_count == 4:
                confidence = 0.95

        triggered = confidence >= self.confidence_threshold
        explanation = (
            "Bystanders perceive volatile short-chain fruit esters (ethyl butyrate, hexyl acetate) and "
            "solvent-like Benzyl Acetate tethered directly to excessive Ethyl Maltol and hollow linear musks. "
            "The absence of natural botanical fixatives produces a candied, loud, mall-counter body mist sillage."
            if triggered
            else "Balanced natural-synthetic architecture; lacks unrefined high-sugar body mist markers."
        )

        return IllusionResult(
            illusion_id=ILLUSION_BATH_AND_BODY_WORKS,
            triggered=triggered,
            confidence=round(confidence, 4),
            dominant_drivers=drivers,
            bystander_explanation=explanation,
            threshold_metrics={"fruit_esters_pct": fruit_esters, "ethyl_maltol_pct": em, "musks_pct": hollow_musks},
        )
