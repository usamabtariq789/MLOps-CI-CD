"""Pipeline unit tests, unknown-category resilience, and behavioral checks."""

import unittest

import pandas as pd

from src.config import DATA_PATH, MODELS_DIR
from src.data_loader import chronological_split, load_clean_data, split_features_target
from src.pipeline import CommitFeatureTransformer, build_model_pipeline


class TestModelPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = load_clean_data(DATA_PATH)
        train_df, _, _ = chronological_split(df)
        cls.X_train, cls.y_train = split_features_target(train_df)

    def test_transformer_learns_cap_from_fit_only(self):
        small = self.X_train.iloc[:100].copy()
        transformer = CommitFeatureTransformer(cap_quantile=0.99).fit(small)
        expected_cap = float(small["git_diff_src_churn"].quantile(0.99))
        self.assertAlmostEqual(transformer.src_churn_cap_, expected_cap, places=5)

    def test_logreg_and_hgb_pipelines_predict_valid_probabilities(self):
        sample_X = self.X_train.iloc[:400]
        sample_y = self.y_train.iloc[:400]
        for model_type in ("logreg", "hgb"):
            with self.subTest(model_type=model_type):
                pipe = build_model_pipeline(model_type)
                pipe.fit(sample_X, sample_y)
                probs = pipe.predict_proba(sample_X.iloc[:20])[:, 1]
                self.assertEqual(len(probs), 20)
                self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())

    def test_unseen_categories_handled_without_error(self):
        pipe = build_model_pipeline("logreg").fit(self.X_train.iloc[:300], self.y_train.iloc[:300])
        unseen = self.X_train.iloc[:2].copy()
        unseen.loc[:, "branch_type"] = "hotfix"
        unseen.loc[:, "gh_lang"] = "go"
        probs = pipe.predict_proba(unseen)[:, 1]
        self.assertEqual(len(probs), 2)
        self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())

    def test_behavioral_prev_build_failed_increases_risk(self):
        import joblib

        model_path = MODELS_DIR / "champion_model.joblib"
        if model_path.exists():
            pipe = joblib.load(model_path)
        else:
            pipe = build_model_pipeline("logreg").fit(self.X_train, self.y_train)

        base_row = pd.DataFrame([self.X_train.iloc[0].to_dict()])
        passed_prev = base_row.copy()
        passed_prev["prev_build_failed"] = 0
        failed_prev = base_row.copy()
        failed_prev["prev_build_failed"] = 1

        p_pass = float(pipe.predict_proba(passed_prev)[0, 1])
        p_fail = float(pipe.predict_proba(failed_prev)[0, 1])
        self.assertGreater(p_fail, p_pass)


if __name__ == "__main__":
    unittest.main()
