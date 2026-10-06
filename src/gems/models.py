"""Models for fault prediction.

Planned:
1. Baseline: gradient boosting (LightGBM) treating unlabeled pixels as negatives.
2. Positive-unlabeled (PU) learning, since the absence of a mapped fault does not
   mean the absence of a fault (Bekker & Davis 2020, Machine Learning 109:719-760).
"""
