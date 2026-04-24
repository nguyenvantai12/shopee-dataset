import pandas as pd
import glob
import os
import sys

# Ensure Unicode-safe console output on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "product-details", "data")
DEFAULT_OUTPUT_FILE = os.path.join(PROJECT_ROOT, "data", "processed", "processed_shopee_data.csv")

def prepare_data(
    raw_dir: str = DEFAULT_RAW_DIR,
    output_file: str = DEFAULT_OUTPUT_FILE,
    max_files: int | None = 10,
):
    print("Loading data files...")
    # Get all CSV files
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir!r}. "
            "Expected raw snapshots under data/raw/product-details/data."
        )
    
    sample_files = csv_files if (max_files is None) else csv_files[:max_files]
    print(f"Combining {len(sample_files)} file(s)...")
    
    df_list = []
    for f in sample_files:
        temp_df = pd.read_csv(f)
        df_list.append(temp_df)
    
    df = pd.concat(df_list, ignore_index=True)
    print(f"Total records: {len(df)}")
    
    # Selecting relevant columns
    cols = ['title', 'priceMin', 'ratingAvg', 'ratingCount', 'commentCount', 'shopFollowerCount']
    df = df[cols]
    
    # 1. Preprocessing
    print("Cleaning data...")
    # Handle missing values
    df['ratingCount'] = df['ratingCount'].fillna(0)
    df['commentCount'] = df['commentCount'].fillna(0)
    df['ratingAvg'] = df['ratingAvg'].fillna(df['ratingAvg'].median())
    df['shopFollowerCount'] = df['shopFollowerCount'].fillna(0)
    df['priceMin'] = pd.to_numeric(df['priceMin'], errors='coerce').fillna(0)
    
    # 2. Proxy for sold
    df['sold'] = df['ratingCount'] + df['commentCount']
    
    # 3. Labeling (Success = 1 if sold > median, else 0)
    median_sold = df['sold'].median()
    print(f"Median sold value: {median_sold}")
    df['label'] = (df['sold'] > median_sold).astype(int)
    
    # Save the processed data
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"Processed data saved to {output_file}")
    print(f"Class distribution:\n{df['label'].value_counts(normalize=True)}")

if __name__ == "__main__":
    prepare_data()
