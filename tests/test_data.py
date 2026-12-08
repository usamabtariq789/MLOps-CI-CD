"""Data integrity, leakage prevention, and chronological split unit tests."""

import unittest

from src.config import DATA_PATH, INPUT_FEATURES, LEAKAGE_COLS, TIMESTAMP_COL
from src.data_loader import chronological_split, load_clean_data, split_features_target


class TestDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_clean_data(DATA_PATH)

    def test_dataset_cleanliness(self):
        self.assertEqual(len(self.df), 4928)
        self.assertEqual(int(self.df.isna().sum().sum()), 0)
        self.assertEqual(int(self.df["tr_build_id"].duplicated().sum()), 0)

    def test_no_post_build_leakage_in_features(self):
        overlap = set(INPUT_FEATURES).intersection(LEAKAGE_COLS)
        self.assertEqual(overlap, set())

    def test_chronological_split_ordering(self):
        train_df, val_df, test_df = chronological_split(self.df, train_frac=0.70, val_frac=0.15)
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(self.df))
        self.assertLessEqual(train_df[TIMESTAMP_COL].max(), val_df[TIMESTAMP_COL].min())
        self.assertLessEqual(val_df[TIMESTAMP_COL].max(), test_df[TIMESTAMP_COL].min())

    def test_split_features_target_shapes(self):
        X, y = split_features_target(self.df)
        self.assertEqual(list(X.columns), INPUT_FEATURES)
        self.assertEqual(len(X), len(y))
        self.assertTrue(set(y.unique()).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
