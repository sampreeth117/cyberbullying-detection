"""Download, harmonize, and merge Hugging Face cyberbullying datasets into data/cyberbullying_tweets.csv."""

import pandas as pd
from datasets import load_dataset

from src.config import CATEGORIES, DEFAULT_DATASET_PATH, RANDOM_STATE
from src.dataset import _SAMPLE_TEMPLATES

# Short 1-3 word phrases & modern abbreviations across all 6 categories
_SHORT_PHRASE_EXAMPLES = [
    # not_cyberbullying (safe short phrases & chat acronyms)
    ("gg", "not_cyberbullying"),
    ("gg wp", "not_cyberbullying"),
    ("ty", "not_cyberbullying"),
    ("tysm", "not_cyberbullying"),
    ("np", "not_cyberbullying"),
    ("brb", "not_cyberbullying"),
    ("tbh nice job", "not_cyberbullying"),
    ("imo great work", "not_cyberbullying"),
    ("good morning", "not_cyberbullying"),
    ("happy birthday", "not_cyberbullying"),
    ("well played", "not_cyberbullying"),
    ("love this", "not_cyberbullying"),
    ("sounds good", "not_cyberbullying"),
    ("thank you", "not_cyberbullying"),
    ("great post", "not_cyberbullying"),
    # gender
    ("dumb bitch", "gender"),
    ("btch", "gender"),
    ("stupid thot", "gender"),
    ("typical female", "gender"),
    ("weak man", "gender"),
    ("like a girl", "gender"),
    ("kitchen woman", "gender"),
    ("simp", "gender"),
    # religion
    ("dumb muslim", "religion"),
    ("fake christian", "religion"),
    ("cultist", "religion"),
    ("religious freak", "religion"),
    ("stupid mosque", "religion"),
    ("trash religion", "religion"),
    # age
    ("ok boomer", "age"),
    ("shut up boomer", "age"),
    ("stupid kid", "age"),
    ("dumb teenager", "age"),
    ("old grandpa", "age"),
    ("clueless grandma", "age"),
    ("little brat", "age"),
    # ethnicity
    ("go back", "ethnicity"),
    ("illegal alien", "ethnicity"),
    ("foreign trash", "ethnicity"),
    ("racist slur", "ethnicity"),
    ("white trash", "ethnicity"),
    # other_cyberbullying
    ("kys", "other_cyberbullying"),
    ("kms", "other_cyberbullying"),
    ("stfu", "other_cyberbullying"),
    ("gtfo", "other_cyberbullying"),
    ("pos", "other_cyberbullying"),
    ("ur trash", "other_cyberbullying"),
    ("u r pathetic", "other_cyberbullying"),
    ("total loser", "other_cyberbullying"),
    ("mindless npc", "other_cyberbullying"),
    ("absolute clown", "other_cyberbullying"),
    ("delete ur account", "other_cyberbullying"),
    ("worthless idiot", "other_cyberbullying"),
]


def build_merged_dataset() -> pd.DataFrame:
    """Download Hugging Face datasets, harmonize schemas, and save merged CSV."""
    # 1. Primary 6-class dataset: AnikaBasu/CyberbullyingDataset
    anika = load_dataset("AnikaBasu/CyberbullyingDataset", split="train").to_pandas()
    df_anika = anika[["instruction", "output"]].rename(
        columns={"instruction": "text", "output": "label"}
    )
    df_anika["label"] = df_anika["label"].astype(str).str.strip()
    df_anika = df_anika[df_anika["label"].isin(CATEGORIES)]

    # 2. Supplementary 3-class dataset: tdavidson/hate_speech_offensive (balanced sample)
    davidson = load_dataset("tdavidson/hate_speech_offensive", split="train").to_pandas()
    neither = (
        davidson[davidson["class"] == 2][["tweet"]]
        .rename(columns={"tweet": "text"})
        .sample(n=450, random_state=RANDOM_STATE)
    )
    neither["label"] = "not_cyberbullying"

    hate = (
        davidson[davidson["class"] == 0][["tweet"]]
        .rename(columns={"tweet": "text"})
        .sample(n=250, random_state=RANDOM_STATE)
    )
    hate["label"] = "other_cyberbullying"

    offensive = (
        davidson[davidson["class"] == 1][["tweet"]]
        .rename(columns={"tweet": "text"})
        .sample(n=150, random_state=RANDOM_STATE)
    )
    offensive["label"] = "other_cyberbullying"

    # 3. Short phrases, modern abbreviations & generalizable 6-class examples
    short_rows = list(_SHORT_PHRASE_EXAMPLES)
    for label, templates in _SAMPLE_TEMPLATES.items():
        for text in templates:
            short_rows.append((text, label))
    df_short = pd.DataFrame(short_rows, columns=["text", "label"])

    merged = pd.concat([df_anika, neither, hate, offensive, df_short], ignore_index=True)
    merged["text"] = merged["text"].astype(str).str.strip()
    merged = merged[merged["text"] != ""].drop_duplicates(subset=["text"]).reset_index(drop=True)

    DEFAULT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(DEFAULT_DATASET_PATH, index=False)
    return merged


if __name__ == "__main__":
    df = build_merged_dataset()
    print(f"Saved merged dataset to {DEFAULT_DATASET_PATH} ({len(df)} rows)")
    print(df["label"].value_counts())
