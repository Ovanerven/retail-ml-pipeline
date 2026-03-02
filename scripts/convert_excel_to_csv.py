import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).parent.parent
    default_xlsx = base_dir / "data" / "raw" / "online_retail_II.xlsx"
    default_csv = base_dir / "data" / "raw" / "online_retail_II.csv"

    p = argparse.ArgumentParser(description="Convert Online Retail II XLSX to CSV.")
    p.add_argument(
        "--xlsx",
        type=Path,
        default=default_xlsx,
        help="Path to online_retail_II.xlsx (default: data/raw/online_retail_II.xlsx).",
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=default_csv,
        help="Output CSV path (default: data/raw/online_retail_II.csv).",
    )
    p.add_argument(
        "--sheet",
        default="Year 2009-2010",
        help="Excel sheet name to export (default: 'Year 2009-2010').",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    excel_file: Path = args.xlsx
    csv_file: Path = args.csv

    if not excel_file.exists():
        raise FileNotFoundError(f"XLSX not found: {excel_file}")

    csv_file.parent.mkdir(parents=True, exist_ok=True)

print(f"Converting {excel_file} to CSV...")
df = pd.read_excel(excel_file, sheet_name=args.sheet, engine="openpyxl")
print(f"Loaded {len(df)} rows")
print(f"Columns: {list(df.columns)}")

df.to_csv(csv_file, index=False)

print(f"Successfully saved to {csv_file}")
print(f"File size: {csv_file.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
