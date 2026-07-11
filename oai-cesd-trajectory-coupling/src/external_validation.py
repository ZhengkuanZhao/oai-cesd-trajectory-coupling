#!/usr/bin/env python3
"""
external_validation.py - TEMPLATE / STUB (NOT EXECUTED IN THIS STUDY).

================================================================================
This study has NO external validation cohort. It is an explanatory longitudinal
trajectory analysis of a single cohort (the OAI clinical release). Its rigour
comes from multiwave within-person modelling, bootstrap CIs, a measurement-
comparability screen and trajectory-class diagnostics - not from external
transportability testing.

This file is a TRANSPARENT TEMPLATE for FUTURE replication should an independent
multiwave cohort with repeated CES-D and WOMAC become available (e.g., the
Multicenter Osteoarthritis Study [MOST], or a harmonised CHARLS/ELSA subset). It
is intentionally not wired into run_all.py and produces no manuscript result.
Running it without a genuine external dataset raises NotImplementedError.
================================================================================

Intended workflow (when an external multiwave cohort is available):
  1. Harmonise CES-D items and WOMAC to the same scoring and domain definitions
     (config.DOMAIN_ITEM_NUMBERS; identical reverse-scoring and worst-knee rule).
  2. Re-estimate growth-curve and trajectory-class models and compare class
     shapes / prevalences (replication of phenotyping).
  3. Re-fit the observed-score within-person cross-lagged model and compare
     standardized knee->mood and mood->knee coefficients with the OAI estimates.
  4. Optionally fit the latent RI-CLPM (code/sem_templates/) in both cohorts.
"""
from __future__ import annotations
from pathlib import Path


def harmonise_external(path: Path):
    raise NotImplementedError(
        "No external multiwave cohort is bundled. Harmonise CES-D/WOMAC to the "
        "development schema before use; see the module docstring.")


if __name__ == "__main__":
    raise SystemExit(
        "external_validation.py is a template stub and is not part of this study. "
        "No external cohort is available; see the docstring for the future workflow.")
