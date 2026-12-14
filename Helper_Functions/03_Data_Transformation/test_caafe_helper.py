"""Offline regression checks for the provider-agnostic CAAFE helper."""
import importlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

helper = importlib.import_module('Helper_Functions.03_Data_Transformation.caafe')


class CAAFEHelperTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            'a': [-1, -1, 1, 1] * 20,
            'b': [-1, 1, -1, 1] * 20,
            'target': [1, 0, 0, 1] * 20,
        })

    def test_improving_proposal_and_input_preservation(self):
        original = self.data.copy(deep=True)
        def generate(prompt, features):
            self.assertNotIn('target', features)
            features['interaction'] = features.a * features.b
            return features, 'Sign agreement'
        result, history = helper.caafe_feature_engineering(
            self.data, 'target', generate, 'Sign agreement',
            cv=2, max_iterations=1, return_history=True,
        )
        self.assertTrue(history[1]['accepted'])
        self.assertGreater(history[1]['score'], history[0]['score'])
        self.assertIn('interaction', result)
        pd.testing.assert_frame_equal(self.data, original)

    def test_nullable_categorical_features(self):
        self.data['text'] = pd.Series(['a', 'b', None, 'a'] * 20, dtype='string')
        self.data['flag'] = pd.Series([True, False, None, True] * 20, dtype='boolean')
        original = self.data.copy(deep=True)
        result = helper.caafe_feature_engineering(
            self.data, 'target', lambda p, x: x, 'Nullable features',
            cv=2, max_iterations=0,
        )
        pd.testing.assert_frame_equal(result, original.drop(columns='target'))
        pd.testing.assert_frame_equal(self.data, original)

    def test_invalid_proposal_is_reported_and_retried(self):
        prompts = []
        def generate(prompt, features):
            prompts.append(prompt)
            return features.iloc[:-1] if len(prompts) == 1 else features
        result, history = helper.caafe_feature_engineering(
            self.data, 'target', generate, 'Repair', cv=2,
            max_iterations=2, return_history=True,
        )
        self.assertIsNone(history[1]['score'])
        self.assertIn('Previous proposal error:', prompts[1])
        self.assertFalse(history[2]['accepted'])
        pd.testing.assert_frame_equal(result, self.data.drop(columns='target'))

    def test_duplicate_target_is_rejected(self):
        duplicate = pd.concat([self.data, self.data[['target']]], axis=1)
        with self.assertRaisesRegex(ValueError, 'unique'):
            helper.caafe_feature_engineering(duplicate, 'target', lambda p, x: x, '')

    def test_nonfinite_scores_are_rejected(self):
        with patch.object(helper, 'cross_val_score', return_value=np.array([1., np.nan])):
            with self.assertRaisesRegex(ValueError, 'finite'):
                helper.caafe_feature_engineering(
                    self.data, 'target', lambda p, x: x, '', cv=2,
                )


if __name__ == '__main__':
    unittest.main()
