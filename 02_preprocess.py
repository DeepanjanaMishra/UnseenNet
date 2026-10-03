import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ---- Settings ----
INPUT_FILE = os.path.join("data", "interim", "merged.pkl")
OUTPUT_FOLDER = os.path.join("data", "processed")

RANDOM_SEED = 42           # fixed seed so the split is reproducible
VALIDATION_SHARE = 0.15    # share of benign rows used for validation
TEST_SHARE = 0.15          # share of benign rows used for testing
DROP_DESTINATION_PORT = True

INFO_COLUMNS = ["Label", "Source_File"]   # not model inputs, kept for analysis

summary = {}  # collects real numbers from this run, useful for the report


def show_step(number, title):
    print("\n" + "=" * 60)
    print(f"STEP {number}: {title}")
    print("=" * 60)


def print_label_counts(labels, heading):
    print(heading)
    for label, count in labels.value_counts().items():
        print(f"    {label:<35} {count:>10,}")


def get_feature_columns(df):
    return [c for c in df.columns if c not in INFO_COLUMNS + ["Is_Attack"]]


# ------------------------------------------------------------
show_step(1, "Load merged data")
df = pd.read_pickle(INPUT_FILE)
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
summary["rows_after_merge"] = int(len(df))

# ------------------------------------------------------------
show_step(2, "Remove duplicated column")
# CICIDS2017 contains "Fwd Header Length" twice. Pandas renames the second
# one to "Fwd Header Length.1". We check it really is a copy before dropping.
if "Fwd Header Length.1" in df.columns:
    if df["Fwd Header Length"].equals(df["Fwd Header Length.1"]):
        df = df.drop(columns=["Fwd Header Length.1"])
        print("'Fwd Header Length.1' is an exact copy of 'Fwd Header Length' -> dropped")
    else:
        print("WARNING: 'Fwd Header Length.1' is NOT an exact copy. Kept it. Check manually.")
else:
    print("No duplicated column found.")

# ------------------------------------------------------------
show_step(3, "Handle infinite and missing values")
feature_columns = get_feature_columns(df)

inf_per_column = np.isinf(df[feature_columns]).sum()
inf_per_column = inf_per_column[inf_per_column > 0]
print("Columns containing infinite values:")
print(inf_per_column.to_string() if len(inf_per_column) > 0 else "    none")

# Infinite values usually appear in rate features (e.g. Flow Bytes/s)
# when the flow duration is 0. We treat them as missing.
df[feature_columns] = df[feature_columns].replace([np.inf, -np.inf], np.nan)

nan_per_column = df[feature_columns].isna().sum()
nan_per_column = nan_per_column[nan_per_column > 0]
print("\nColumns containing missing values (including former infinities):")
print(nan_per_column.to_string() if len(nan_per_column) > 0 else "    none")

bad_rows = df[feature_columns].isna().any(axis=1)
print(f"\nRows with at least one missing value: {bad_rows.sum():,} "
      f"({100 * bad_rows.mean():.3f}% of all rows)")
print_label_counts(df.loc[bad_rows, "Label"], "  These rows belong to:")

df = df[~bad_rows]
print(f"Rows remaining: {len(df):,}")
summary["rows_removed_missing_or_inf"] = int(bad_rows.sum())

# ------------------------------------------------------------
show_step(4, "Remove duplicate rows")
feature_columns = get_feature_columns(df)

# Exact duplicates: same features AND same label.
exact_dupes = df.duplicated(subset=feature_columns + ["Label"])
print(f"Exact duplicate rows: {exact_dupes.sum():,}")
print_label_counts(df.loc[exact_dupes, "Label"], "  Duplicates by label:")
df = df[~exact_dupes]
summary["rows_removed_exact_duplicates"] = int(exact_dupes.sum())

# Conflicting rows: identical features but different labels.
conflicts = df.duplicated(subset=feature_columns, keep=False)
print(f"\nRows with identical features but different labels: {conflicts.sum():,}")
print_label_counts(df.loc[conflicts, "Label"], "  Conflicting rows by label:")
df = df[~conflicts]
summary["rows_removed_label_conflicts"] = int(conflicts.sum())

print(f"\nRows remaining: {len(df):,}")

# ------------------------------------------------------------
show_step(5, "Destination Port")
# Destination Port-443
if DROP_DESTINATION_PORT and "Destination Port" in df.columns:
    df = df.drop(columns=["Destination Port"])
    print("Dropped 'Destination Port'")
else:
    print("Kept 'Destination Port'")
summary["destination_port_dropped"] = DROP_DESTINATION_PORT

# ------------------------------------------------------------
show_step(6, "Create binary target")
df["Is_Attack"] = (df["Label"] != "BENIGN").astype(int)
print(f"Benign rows (0): {(df['Is_Attack'] == 0).sum():,}")
print(f"Attack rows (1): {(df['Is_Attack'] == 1).sum():,}")
print_label_counts(df["Label"], "\nFinal label distribution after cleaning:")
summary["final_label_counts"] = {k: int(v) for k, v in df["Label"].value_counts().items()}

# ------------------------------------------------------------
show_step(7, "Split into train / validation / test")
benign = df[df["Is_Attack"] == 0]
attacks = df[df["Is_Attack"] == 1]

# First split: train vs (validation + test)
benign_train, benign_rest = train_test_split(
    benign, test_size=VALIDATION_SHARE + TEST_SHARE, random_state=RANDOM_SEED
)
# Second split: divide the rest into validation and test
benign_val, benign_test = train_test_split(
    benign_rest, test_size=TEST_SHARE / (VALIDATION_SHARE + TEST_SHARE), random_state=RANDOM_SEED
)

train_df = benign_train
val_df = benign_val
test_df = pd.concat([benign_test, attacks])  # every attack row goes only to test

print(f"Train      : {len(train_df):>10,} rows (benign only)")
print(f"Validation : {len(val_df):>10,} rows (benign only)")
print(f"Test       : {len(test_df):>10,} rows "
      f"({len(benign_test):,} benign + {len(attacks):,} attack)")
print_label_counts(test_df["Label"], "\nTest set by label:")

summary["train_rows"] = int(len(train_df))
summary["validation_rows"] = int(len(val_df))
summary["test_rows_benign"] = int(len(benign_test))
summary["test_rows_attack"] = int(len(attacks))

# ------------------------------------------------------------
show_step(8, "Drop features that are constant in training data")
feature_columns = get_feature_columns(train_df)

# A column with only one value in training gives the autoencoder nothing to learn.
# This is decided from TRAINING data only, to avoid leakage.
constant_columns = [c for c in feature_columns if train_df[c].nunique() <= 1]
print(f"Constant columns in training data: {len(constant_columns)}")
for column in constant_columns:
    varies_in_test = test_df[column].nunique() > 1
    note = "  <- varies in test set (note for discussion)" if varies_in_test else ""
    print(f"    {column}{note}")

feature_columns = [c for c in feature_columns if c not in constant_columns]
print(f"\nFeatures kept for the model: {len(feature_columns)}")
summary["constant_columns_dropped"] = constant_columns
summary["number_of_features"] = len(feature_columns)

# ------------------------------------------------------------
show_step(9, "Scale features (fit on training data only)")
# Normalization
scaler = MinMaxScaler()
X_train = scaler.fit_transform(train_df[feature_columns]).astype("float32")
X_val = scaler.transform(val_df[feature_columns]).astype("float32")
X_test = scaler.transform(test_df[feature_columns]).astype("float32")

for name, X in [("Train", X_train), ("Validation", X_val), ("Test", X_test)]:
    print(f"{name:<11} shape={X.shape}  min={X.min():.4f}  max={X.max():.4f}")
print("\nTrain is exactly 0 to 1. Validation/test may go outside this range,")
print("because they contain values the scaler never saw. That is expected, not a bug.")

# Sanity check: no NaN or inf should be left
for name, X in [("Train", X_train), ("Validation", X_val), ("Test", X_test)]:
    if not np.isfinite(X).all():
        raise ValueError(f"{name} still contains NaN or infinite values")
print("Sanity check passed: no NaN or infinite values in scaled data.")

# ------------------------------------------------------------
show_step(10, "Save outputs")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

np.save(os.path.join(OUTPUT_FOLDER, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_FOLDER, "X_val.npy"), X_val)
np.save(os.path.join(OUTPUT_FOLDER, "X_test.npy"), X_test)

# Labels are saved separately.
val_df[["Label", "Source_File", "Is_Attack"]].to_csv(
    os.path.join(OUTPUT_FOLDER, "val_labels.csv"), index=False)
test_df[["Label", "Source_File", "Is_Attack"]].to_csv(
    os.path.join(OUTPUT_FOLDER, "test_labels.csv"), index=False)

# The Streamlit app must use the same scaler and the same column order.
joblib.dump(scaler, os.path.join(OUTPUT_FOLDER, "scaler.joblib"))
with open(os.path.join(OUTPUT_FOLDER, "feature_columns.json"), "w") as f:
    json.dump(feature_columns, f, indent=2)

with open(os.path.join(OUTPUT_FOLDER, "preprocessing_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(f"Saved to {OUTPUT_FOLDER}:")
for name in sorted(os.listdir(OUTPUT_FOLDER)):
    print("   ", name)
print("\nPreprocessing finished.")

"""
Steps:
  1. Load the merged data
  2. Remove the duplicated column "Fwd Header Length.1"
  3. Handle infinite and missing values
  4. Remove duplicate rows (and rows with conflicting labels)
  5. Drop Destination Port (optional, see setting below)
  6. Create a binary target: 0 = benign, 1 = attack
  7. Split the data:
       train      -> benign only (the autoencoder learns "normal" from this)
       validation -> benign only (used later to choose the threshold)
       test       -> held-out benign + ALL attack rows
  8. Drop features that are constant in the training data
  9. Scale features (scaler fitted on the training data ONLY)
 10. Save everything for the model, threshold and Streamlit steps
"""