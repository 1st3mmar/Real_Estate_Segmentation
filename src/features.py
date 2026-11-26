"""
features.py  -  feature-engineering code shared by the notebooks AND the Streamlit app.

Why a shared file?
    The Streamlit app must transform a new property EXACTLY like the training data.
    Keeping the feature code in ONE place removes any risk of "training/serving skew".

Only standard scikit-learn objects are stored inside the .pkl files, so joblib can load
them anywhere; this module is only needed to (re)build features from raw columns.
"""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# --------------------------------------------------------------------------------------
# Amenities: the 14 distinct values that really exist in the 'amenities' column
# (the notebook 02 checks that no other value appears in the data).
# --------------------------------------------------------------------------------------
AMENITY_NAMES = [
    "Balcony", "Built in Kitchen Appliances", "Central A/C & heating", "Covered Parking",
    "Electricity Meter", "Elevator", "Landline", "Maids Room", "Natural Gas",
    "Pets Allowed", "Pool", "Private Garden", "Security", "Water Meter",
]


def amenity_column(name: str) -> str:
    """'Central A/C & heating' -> 'amen_central_a_c_heating' (safe column name)."""
    return "amen_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


AMENITY_COLUMNS = [amenity_column(a) for a in AMENITY_NAMES]

# --------------------------------------------------------------------------------------
# Final feature set used for clustering (chosen in notebook 03)
# --------------------------------------------------------------------------------------
MIN_LISTINGS_PER_LOCATION = 100          # rarer areas are merged into "Other"
NUMERIC_FEATURES = ["log_price", "log_area", "bedrooms", "bathrooms", "amenity_count"]
CATEGORICAL_FEATURES = ["property_type", "location_group"]
BINARY_FEATURES = ["is_furnished"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


def kept_locations(area_names: pd.Series, min_listings: int = MIN_LISTINGS_PER_LOCATION):
    """Broad areas that have at least `min_listings` listings (these keep their own name)."""
    counts = area_names.value_counts()
    return sorted(counts[counts >= min_listings].index.tolist())


def group_location(area_names: pd.Series, kept) -> pd.Series:
    """High-cardinality location handling: rare areas -> 'Other'."""
    return area_names.where(area_names.isin(kept), "Other")


def add_model_features(df: pd.DataFrame, kept) -> pd.DataFrame:
    """
    Create the engineered columns from cleaned columns.
    Needs: price, area, area_name, bedrooms, bathrooms, property_type, is_furnished
           and either 'amenity_count' or the 14 amenity flag columns.
    """
    out = df.copy()
    out["price_per_sqm"] = out["price"] / out["area"]
    out["log_price"] = np.log1p(out["price"])
    out["log_area"] = np.log1p(out["area"])
    out["log_price_per_sqm"] = np.log1p(out["price_per_sqm"])
    if "amenity_count" not in out.columns:
        # NaN stays NaN when ALL flags are NaN (= amenities unknown), 0 means "none listed"
        out["amenity_count"] = out[AMENITY_COLUMNS].sum(axis=1, min_count=1)
    out["location_group"] = group_location(out["area_name"], kept)
    return out


def build_preprocessor(numeric=None, categorical=None, binary=None) -> ColumnTransformer:
    """
    ColumnTransformer used for every feature set.
      * numeric     -> median imputation + StandardScaler   (puts all numbers on one scale)
      * categorical -> OneHotEncoder                        (no arbitrary label encoding)
      * binary      -> mean imputation, NOT scaled          (flags/multi-hot stay 0/1)
    'Not Available' was turned into NaN in the cleaning step, so imputation is explicit here.
    """
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    binary = BINARY_FEATURES if binary is None else binary
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), list(numeric)))
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                      list(categorical)))
    if binary:
        parts.append(("bin", SimpleImputer(strategy="mean"), list(binary)))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
