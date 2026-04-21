"""Download the MIT-BIH Arrhythmia Database from PhysioNet."""

import argparse
from pathlib import Path

import wfdb


def main():
    parser = argparse.ArgumentParser(description="Download MIT-BIH dataset")
    parser.add_argument("--data_dir", default="./data/mitbih", help="Target directory")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MIT-BIH Arrhythmia Database → {data_dir}")
    wfdb.dl_database("mitdb", str(data_dir))
    print("Download complete.")


if __name__ == "__main__":
    main()
