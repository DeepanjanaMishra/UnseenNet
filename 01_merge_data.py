import os
import pandas as pd

# ---- Settings: change these paths if your folders are different ----
RAW_FOLDER = os.path.join("MachineLearningCSV", "MachineLearningCVE")
OUTPUT_FOLDER = os.path.join("data", "interim")
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "merged.pkl")


def clean_label(label_column):
    # Some Web Attack labels contain a broken dash character, example "Web Attack � Brute Force".
    # Replacing non-English character with a normal "-".
    cleaned = label_column.astype(str)
    cleaned = cleaned.str.replace(r"[^\x00-\x7F]+", "-", regex=True)
    cleaned = cleaned.str.replace(r"\s+", " ", regex=True)
    cleaned = cleaned.str.strip()
    return cleaned


# ---- Find the CSV files ----
csv_files = sorted(name for name in os.listdir(RAW_FOLDER) if name.endswith(".csv"))

if len(csv_files) == 0:
    raise FileNotFoundError(f"No CSV files found in {RAW_FOLDER}")

print(f"Found {len(csv_files)} CSV files in {RAW_FOLDER}")
for name in csv_files:
    print("  -", name)

# ---- Load each file one by one ----
parts = []
reference_columns = None

for file_name in csv_files:
    file_path = os.path.join(RAW_FOLDER, file_name)
    print("\n" + "-" * 60)
    print(f"Loading {file_name}")

    # latin1 encoding is used because a few labels contain a byte
    # that is not valid UTF-8 and would otherwise cause an error.
    df = pd.read_csv(file_path, encoding="latin1", low_memory=False)
    print(f"  Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Column names in CICIDS2017 have leading spaces, e.g. " Destination Port".
    df.columns = df.columns.str.strip()

    # Some files contain fully empty rows that have no label. Remove them.
    empty_rows = df["Label"].isna().sum()
    if empty_rows > 0:
        print(f"  Removing {empty_rows:,} empty rows (no Label)")
        df = df.dropna(subset=["Label"])

    df["Label"] = clean_label(df["Label"])

    # Convert every feature column to a number (float32) to save memory
    feature_columns = [c for c in df.columns if c != "Label"]
    for column in feature_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("float32")

    # Every file must have the same columns in the same order before merging.
    if reference_columns is None:
        reference_columns = list(df.columns)
    elif list(df.columns) != reference_columns:
        raise ValueError(f"{file_name} has different columns from the first file. Check it before merging.")

    df["Source_File"] = file_name

    print(f"  After cleaning: {len(df):,} rows")
    print("  Labels in this file:")
    for label, count in df["Label"].value_counts().items():
        print(f"    {label:<35} {count:>10,}")

    parts.append(df)

# ---- Merge everything ----
print("\n" + "=" * 60)
print("MERGING ALL FILES")
print("=" * 60)

merged = pd.concat(parts, ignore_index=True)
del parts  # free memory

print(f"Merged shape: {merged.shape[0]:,} rows x {merged.shape[1]} columns")
print(f"Memory used: {merged.memory_usage(deep=True).sum() / 1024**3:.2f} GB")

print("\nLabel distribution in the full dataset:")
label_counts = merged["Label"].value_counts()
for label, count in label_counts.items():
    percent = 100 * count / len(merged)
    print(f"  {label:<35} {count:>10,}  ({percent:.3f}%)")

print("\nRows per file:")
for file_name, count in merged["Source_File"].value_counts().sort_index().items():
    print(f"  {file_name:<60} {count:>10,}")

# ---- Save ----
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
merged.to_pickle(OUTPUT_FILE)
print(f"\nSaved merged data to {OUTPUT_FILE}")

"""
Working of the file:
  1. Finds every CSV file in the MachineLearningCVE folder
  2. Loads each file and removes extra spaces from column names
  3. Removes completely empty rows (rows with no Label)
  4. Fixes a broken character in some attack labels
  5. Converts all feature columns to numbers (float32, to save memory)
  6. Checks that every file has exactly the same columns
  7. Records which file each row came from (Source_File column)
  8. Joins everything into one table and saves it
"""