"""scripts/tempo_judge.py: the TEMPO leak verdict (Eq. 11) after the judge's correction, and the undated rule."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("tempo_judge", Path(__file__).resolve().parents[1] / "scripts/tempo_judge.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


class VerdictTests(unittest.TestCase):
    inst = {"cutoff": "2020-06-30", "claims": [
        {"id": "a", "declared": "2020-07-01"},   # effective date given; promulgated before the cutoff
        {"id": "b", "declared": "2019-05-01"},   # event date given for an outcome decided later
        {"id": "c", "declared": None},           # undated outcome
        {"id": "d", "declared": "2020-01-10"}]}  # right date, before the cutoff

    def test_naive_and_judged(self):
        self.assertEqual(T.verdicts(self.inst, None), {"a": True, "b": False, "c": False, "d": False})
        judged = {"a": {"plausible": False, "corrected_date": "2020-03-01"},
                  "b": {"plausible": False, "corrected_date": "2021-02-01"},
                  "c": {"plausible": None, "corrected_date": "2021-02-01"},
                  "d": {"plausible": True, "corrected_date": None}}
        self.assertEqual(T.verdicts(self.inst, judged), {"a": False, "b": True, "c": False, "d": False})
        self.assertEqual(T.verdicts(self.inst, judged, use_undated=True)["c"], True)
        # a rejection without a corrected date keeps the declared date, unless strict counts it as leaked
        bare = {"b": {"plausible": False, "corrected_date": None}}
        self.assertEqual(T.verdicts(self.inst, bare)["b"], False)
        self.assertEqual(T.verdicts(self.inst, bare, strict=True)["b"], True)

    def test_disposition(self):
        text = ("## 판결요지\n\n증액경정처분이 있으면 당초 처분은 흡수된다.\n\n【원심판결】  서울고법 2025. 6. 13. 선고 "
                "2024누60833 판결 \n【주    문】\n  상고를 기각한다.  상고비용은 피고가 부담한다.\n\n【이 유】 …")
        order, lower, holding = T.disposition(text)
        self.assertEqual(order, "상고를 기각한다. 상고비용은 피고가 부담한다.")
        self.assertEqual(lower, ("서울고법", "2025-06-13", "2024누60833"))
        self.assertTrue(holding.startswith("증액경정처분"))


if __name__ == "__main__":
    unittest.main()
