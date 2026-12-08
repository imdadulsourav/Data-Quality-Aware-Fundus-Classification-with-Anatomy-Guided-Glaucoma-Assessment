# %% [markdown]
# **common/s00_imports.py** - Imports, dry-run switch (FUNDUS_SMOKE), device and seeding.
#
# Extracted verbatim from notebook cell(s) v3[1]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
import os, io, json, time, math, random, copy, hashlib, glob, warnings, sys, shutil
from pathlib import Path
from collections import Counter, defaultdict

# ── dry-run switch ─────────────────────────────────────────────────────────────
# FUNDUS_SMOKE=1 shrinks every backbone, image size, epoch count and bootstrap so the whole
# notebook runs end to end in minutes. Use it once to check that every dataset path resolves,
# then unset it for the real run. Set it here or as a Kaggle environment variable.
# os.environ["FUNDUS_SMOKE"] = "1"
SMOKE = os.environ.get("FUNDUS_SMOKE", "0") == "1"

import numpy as np
import pandas as pd
import matplotlib
if not hasattr(sys, "ps1") and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                      # headless (script / CI) execution
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import (f1_score, accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve, auc as auc_fn,
                             cohen_kappa_score, balanced_accuracy_score,
                             precision_recall_curve, average_precision_score)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
sns.set_style("whitegrid")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

set_seed(42)
print("Device:", DEVICE, "| SMOKE (dry run):", SMOKE)
print("torch", torch.__version__, "| cv2", cv2.__version__, "| albumentations", A.__version__)
