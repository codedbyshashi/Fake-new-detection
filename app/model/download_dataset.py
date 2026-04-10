import argparse
import logging
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_PATH = DATA_DIR / "isot_fake_news.csv"

FILES = {
    "FAKE": {
        "url": "https://raw.githubusercontent.com/Ppius6/Fake-News-Detection-Model/master/Fake.csv",
        "path": RAW_DIR / "Fake.csv",
    },
    "REAL": {
        "url": "https://raw.githubusercontent.com/Ppius6/Fake-News-Detection-Model/master/True.csv",
        "path": RAW_DIR / "True.csv",
    },
}


def download_file(url: str, destination: Path, force: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        logger.info("Using existing file: %s", destination)
        return
    logger.info("Downloading %s", url)
    urlretrieve(url, destination)
    logger.info("Saved %s", destination)


def prepare_dataset(force: bool = False) -> Path:
    frames = []
    for label, item in FILES.items():
        download_file(item["url"], item["path"], force=force)
        df = pd.read_csv(item["path"])
        required = {"title", "text"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{item['path']} is missing columns: {', '.join(sorted(missing))}")
        df = df[["title", "text"]].copy()
        df["label"] = label
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["text"])
    combined["title"] = combined["title"].fillna("")
    combined["text"] = combined["text"].fillna("")
    combined = combined[combined["text"].str.strip().astype(bool)]
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)
    logger.info("Prepared dataset: %s", OUTPUT_PATH)
    logger.info("Rows: %s", len(combined))
    logger.info("Class counts:\n%s", combined["label"].value_counts().to_string())
    return OUTPUT_PATH


def parse_args():
    parser = argparse.ArgumentParser(description="Download and prepare the ISOT fake news dataset.")
    parser.add_argument("--force", action="store_true", help="Download files again even if they already exist.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(force=args.force)
