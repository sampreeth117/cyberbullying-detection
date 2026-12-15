"""Dataset loading, validation, and starter dataset generation."""

from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import CATEGORIES, DEFAULT_DATASET_PATH, SAMPLE_DATASET_PATH

# Seed templates per category so the app works out-of-the-box without external downloads
_SAMPLE_TEMPLATES = {
    "not_cyberbullying": [
        "Great job on the presentation today, really impressive work!",
        "Hope everyone has a wonderful and relaxing weekend ahead.",
        "Just finished reading that book you recommended, loved the ending.",
        "Can someone share the notes from yesterday's lecture?",
        "Happy birthday! Wishing you all the best this year.",
        "The weather is finally clearing up for our evening walk.",
        "Thanks for helping me debug that tricky issue earlier.",
        "Looking forward to catching up over coffee next week.",
        "Congratulations on passing your certification exam!",
        "This new coffee shop downtown has amazing pastries.",
        "Really enjoyed the community meetup tonight, learned a lot.",
        "Good luck with your upcoming interview, you got this!",
    ],
    "gender": [
        "Girls shouldn't even be allowed in coding competitions, stick to makeup.",
        "Stop acting like such a weak little girl on the team.",
        "Women are way too emotional to handle leadership roles.",
        "Men who cry are pathetic and not real men at all.",
        "Go back to the kitchen instead of posting your opinions online.",
        "No guy wants to listen to a loudmouth female gamer.",
        "She only got promoted because of her looks, not her skills.",
        "Boys shouldn't wear pink, you look ridiculous.",
        "Typical dumb blonde comment, why do women even try?",
        "Shut up, you throw like a girl and ruin the whole match.",
        "Why are females always complaining about everything?",
        "Real men don't talk about feelings, stop being so soft.",
    ],
    "religion": [
        "People of your faith are all brainwashed extremists.",
        "Your religion is a joke and doesn't belong in this country.",
        "All followers of that mosque should be kicked out of the neighborhood.",
        "Stop preaching your backwards religious nonsense everywhere.",
        "Christians are all hypocritical idiots who can't think for themselves.",
        "No one wants your temple people around here, go away.",
        "Muslims are dangerous and shouldn't be trusted anywhere.",
        "Your stupid prayer rituals are embarrassing to watch.",
        "Jewish people are always scheming behind everyone's back.",
        "Atheists have zero morals and are worthless human beings.",
        "That church is full of cultists and fake believers.",
        "Your religious beliefs are pure garbage and medieval.",
    ],
    "age": [
        "Shut up boomer, you're too old to understand how technology works.",
        "Stupid little kid, go back to middle school and get off the internet.",
        "Nobody cares what a clueless teenager thinks about politics.",
        "You're like 50 years old, why are you even on social media, grandpa?",
        "Immature 12 year old crying in the comments again.",
        "Old people are just a burden and should stay out of modern spaces.",
        "Stop talking, high schoolers have zero brain cells.",
        "Okay grandma, time to take your meds and log off forever.",
        "Little brats like you shouldn't have phones at all.",
        "Imagine being a washed-up 40 year old acting like this online.",
        "Dumb gen-z kids ruining everything with their whining.",
        "You're way too young and naive to have any valid opinion here.",
    ],
    "ethnicity": [
        "Go back to your own country, your kind isn't welcome here.",
        "People from your race are all lazy and dishonest.",
        "Stop speaking your weird foreign language in public.",
        "Immigrants like you are ruining our entire city.",
        "Your ethnic background makes you inferior to everyone else.",
        "Nobody wants brown people moving into this neighborhood.",
        "Typical behavior from someone of your nationality, completely trashy.",
        "Why do all people from your country smell so bad?",
        "White trash like you shouldn't even be allowed to vote.",
        "Asians are all robotic cheaters who copy everything.",
        "Get out of here, we don't serve foreigners or your race.",
        "Your accent is disgusting, learn to speak properly or leave.",
    ],
    "other_cyberbullying": [
        "You are an absolute loser and nobody in this school likes you.",
        "Why don't you just delete your account, everyone hates your posts.",
        "Look how ugly and pathetic you are in that profile picture.",
        "Nobody cares about you, stop begging for attention online.",
        "You're the most annoying idiot I have ever seen on this platform.",
        "Everyone laughs behind your back because you're such a freak.",
        "Do us all a favor and disappear, you're completely worthless.",
        "You have zero friends and will always be a failure.",
        "Stop posting your trash art, it looks like a toddler drew it.",
        "You're so stupid it actually hurts to read your messages.",
        "Hope your day is terrible, you deserve all the hate you get.",
        "What a clown, literally the dumbest person in this thread.",
    ],
}

_MODIFIERS = [
    "",
    " seriously.",
    " honestly.",
    " @user",
    " #realtalk",
    " lol",
    " right now",
    " every single time",
]


def generate_sample_dataset(output_path: Path = SAMPLE_DATASET_PATH) -> Path:
    """Create a balanced 6-class sample CSV dataset for local training and demos."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, templates in _SAMPLE_TEMPLATES.items():
        for text in templates:
            for mod in _MODIFIERS:
                rows.append({"text": f"{text}{mod}".strip(), "label": label})

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return output_path


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common column names (e.g. Kaggle tweet_text/cyberbullying_type) to text/label."""
    rename_map = {}
    if "tweet_text" in df.columns and "text" not in df.columns:
        rename_map["tweet_text"] = "text"
    if "cyberbullying_type" in df.columns and "label" not in df.columns:
        rename_map["cyberbullying_type"] = "label"
    if rename_map:
        df = df.rename(columns=rename_map)

    required = {"text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    df = df[["text", "label"]].dropna().drop_duplicates()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"].isin(CATEGORIES)].reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset has no valid rows matching the 6 configured categories.")
    return df


def load_dataset(dataset_path: Path | None = None) -> Tuple[pd.DataFrame, Path]:
    """Load and validate a cyberbullying dataset, falling back to a generated sample dataset."""
    if dataset_path is not None:
        df = pd.read_csv(dataset_path)
        return _standardize_columns(df), dataset_path

    if DEFAULT_DATASET_PATH.exists():
        df = pd.read_csv(DEFAULT_DATASET_PATH)
        return _standardize_columns(df), DEFAULT_DATASET_PATH

    if not SAMPLE_DATASET_PATH.exists():
        generate_sample_dataset(SAMPLE_DATASET_PATH)

    df = pd.read_csv(SAMPLE_DATASET_PATH)
    return _standardize_columns(df), SAMPLE_DATASET_PATH
