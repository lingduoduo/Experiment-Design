"""Independent autofeat-inspired nonlinear feature engineering and selection."""
from .autofeat_transform import AutoFeatRegressor, AutoFeatClassifier, autofeat_transform
from .selection import FeatureSelector

__all__ = ["AutoFeatRegressor", "AutoFeatClassifier", "FeatureSelector", "autofeat_transform"]
