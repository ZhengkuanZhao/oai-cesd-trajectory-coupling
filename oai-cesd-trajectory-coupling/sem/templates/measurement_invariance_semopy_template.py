#!/usr/bin/env python3
"""
Optional semopy scaffold for CES-D domain longitudinal measurement invariance.

The main manuscript reports an item-level comparability screen. A formal CFA
invariance test requires SEM software and additional reviewer-facing decisions
about ordinal treatment, estimators and fit indices.
"""

# Suggested steps:
# 1. Build wide item-level files for one domain across waves.
# 2. Fit configural model: same factor structure, free loadings/intercepts.
# 3. Fit metric model: constrain corresponding item loadings equal over waves.
# 4. Fit scalar model: constrain corresponding loadings and intercepts equal.
# 5. Compare CFI/RMSEA/SRMR changes and report estimator/ordinal handling.
