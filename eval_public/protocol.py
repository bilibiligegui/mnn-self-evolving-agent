"""Pre-registered public-data drill protocol.

Official rules come from
/workspace/geothink-cdm-inventory/GeoThink-CDM清单与草案评审.md
sections 3.1 (addition order) and 3.2 (evaluation and dataset roles).
This file records the pre-registered choices; it does not invent another
usage of the three datasets.
"""

from __future__ import annotations

from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent
DATA_DIR = EVAL_ROOT / "data"
LOG_DIR = EVAL_ROOT / "logs"
SPLIT_DIR = EVAL_ROOT / "splits"
INVENTORY_PATH = Path(
    "/workspace/geothink-cdm-inventory/GeoThink-CDM清单与草案评审.md"
)

# Fixed before any model fitting. Date-stamped seed (Asia/Shanghai, 2026-12-01).
SEED = 20251201
N_BOOT = 1000
BOOT_SEED = 20251202
CLIP = 1e-6

# Student split proportions applied after a single permutation.
TRAIN_N_FRAC20 = 322
VAL_N_FRAC20 = 107
TEST_N_FRAC20 = 107  # 322+107+107 = 536

# 1-based item ids held out for val/test skill-state estimation.
# Rationale recorded before fitting:
# - 5/20 items (25%) as a fixed holdout, never used to estimate state.
# - Item 8 is single-skill (A7 only), reserved for the skill-classification check.
# - Items 6 (A7) and 9 (A2), the other single-skill items, stay in the observed
#   set so those skills can have direct single-skill evidence.
# - The five items span difficulty and Q patterns:
#   3 (A4+A7), 8 (A7), 12 (A7+A8), 17 (A2+A5+A7), 20 (A2+A3+A5+A7).
FRAC20_HOLDOUT_ITEMS_1BASED = (3, 8, 12, 17, 20)

# Interpolation / inconsistency pre-registration.
HIGH_P_THRESHOLD = 0.80

# ASSISTments student split fractions (applied to students who remain after
# independent-attempt filtering). Same seed.
ASSIST_TRAIN_FRAC = 0.60
ASSIST_VAL_FRAC = 0.20
ASSIST_TEST_FRAC = 0.20

# 3.1 addition order (first as baselines; into the mixer only after val
# improvement without harming explanation).
ADDITION_ORDER_31 = (
    "empirical_accuracy",
    "conjunctive_kt_or_joint_bkt",
    "2pl_irt",
    "neuralcdm",
    "dkt",
    "ms_dina",
    "saturated_gdina",
    "dino",
)

# Official starter mix.
STARTER_MODELS = ("dina", "acdm")

# Pre-registered claim rule (3.2): both equal-weight and val-learned weights
# are evaluated once on test. Equal-weight DINA+A-CDM is the official
# first-stage mix. Learned weights are the pre-registered same-mix variant
# (exploratory if students are few). "明显更好" is judged separately for each
# mix against every component and every applicable baseline; the test set is
# not used to choose which mix to report.
FORMAL_FIRST_STAGE_MIX = "equal_dina_acdm"


def frac20_holdout_index() -> tuple[int, ...]:
    return tuple(i - 1 for i in FRAC20_HOLDOUT_ITEMS_1BASED)
