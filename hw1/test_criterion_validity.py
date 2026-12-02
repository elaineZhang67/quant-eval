import unittest
from pathlib import Path

from criterion_validity import compute_all


class CriterionValidityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data_dir = Path(__file__).resolve().parent / "data"
        cls.results = {
            (result.scenario, result.measure): result
            for result in compute_all(data_dir)
        }

    def test_all_context_results(self):
        a = self.results[("all_contexts_all_categories", "delta_a")]
        b = self.results[("all_contexts_all_categories", "delta_b")]
        self.assertEqual((a.contexts, a.pairs, a.concordant), (1000, 190000, 128751))
        self.assertEqual((b.contexts, b.pairs, b.concordant), (1000, 190000, 143561))

    def test_the_context_results(self):
        a = self.results[("starts_with_the_all_categories", "delta_a")]
        b = self.results[("starts_with_the_all_categories", "delta_b")]
        self.assertEqual((a.contexts, a.pairs, a.concordant), (100, 19000, 18846))
        self.assertEqual((b.contexts, b.pairs, b.concordant), (100, 19000, 14287))

    def test_top_three_results(self):
        a = self.results[("all_contexts_target_top_3", "delta_a")]
        b = self.results[("all_contexts_target_top_3", "delta_b")]
        self.assertEqual((a.contexts, a.pairs, a.concordant), (1000, 3000, 3000))
        self.assertEqual((b.contexts, b.pairs, b.concordant), (1000, 3000, 1994))


if __name__ == "__main__":
    unittest.main()
