"""
Builds the SemEval-2016 Task 6 stance detection dataset.

Data is read from semeval2016/{topic}/{split}_text.txt and {split}_labels.txt.
Labels on disk: 0=NONE, 1=AGAINST, 2=FAVOR

Two loading modes:
  - in_topic:    standard train/val/test splits per topic (5 separate classifiers)
  - cross_topic: leave-one-topic-out (train on 4 topics, test on the held-out one)
"""

from pathlib import Path
import urllib.request
import pandas as pd

TOPICS = ["abortion", "atheism", "climate", "feminist", "hillary"]
LABEL_MAP = {0: "NONE", 1: "AGAINST", 2: "FAVOR"}
DATA_DIR = Path(__file__).parent / "semeval2016"

_BASE_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/stance"


def download() -> None:
    """Download SemEval-2016 Task 6 from the TweetEval GitHub repository."""
    files = [f"{split}_{kind}.txt" for split in ("train", "val", "test") for kind in ("text", "labels")]
    for topic in TOPICS:
        (DATA_DIR / topic).mkdir(parents=True, exist_ok=True)
        for filename in files:
            dest = DATA_DIR / topic / filename
            if dest.exists():
                continue
            url = f"{_BASE_URL}/{topic}/{filename}"
            print(f"downloading {topic}/{filename}")
            urllib.request.urlretrieve(url, dest)


def load_topic(topic: str, split: str) -> pd.DataFrame:
    texts = (DATA_DIR / topic / f"{split}_text.txt").read_text().strip().splitlines()
    labels = (DATA_DIR / topic / f"{split}_labels.txt").read_text().strip().splitlines()
    return pd.DataFrame({
        "text": texts,
        "label": [LABEL_MAP[int(l)] for l in labels],
        "topic": topic,
        "split": split,
    })


def load_in_topic() -> dict[str, dict[str, pd.DataFrame]]:
    """Returns {topic: {split: DataFrame}} for standard per-topic splits."""
    return {
        topic: {split: load_topic(topic, split) for split in ("train", "val", "test")}
        for topic in TOPICS
    }


def load_cross_topic(held_out: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on all topics except held_out, test on held_out.

    Returns (train_df, test_df). Val from held-out topic is included in test.
    """
    train_parts = []
    test_parts = []
    for topic in TOPICS:
        for split in ("train", "val", "test"):
            df = load_topic(topic, split)
            if topic == held_out:
                test_parts.append(df)
            else:
                train_parts.append(df)
    return pd.concat(train_parts, ignore_index=True), pd.concat(test_parts, ignore_index=True)


def load_all() -> pd.DataFrame:
    """All examples in a single DataFrame with topic and split columns."""
    parts = [
        load_topic(topic, split)
        for topic in TOPICS
        for split in ("train", "val", "test")
    ]
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    download()
    df = load_all()
    print(f"Total examples: {len(df)}")
    print(df.groupby(["topic", "split", "label"]).size().unstack(fill_value=0).to_string())
    print()
    print("Cross-topic split (held-out=abortion):")
    train, test = load_cross_topic("abortion")
    print(f"  train={len(train)}  test={len(test)}")
    print(f"  test label dist: {test['label'].value_counts().to_dict()}")
