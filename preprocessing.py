# preprocessing.py
import re


def clean_text(text: str) -> str:
    """
    Clean a raw social media post.
    Returns a lowercase, stripped string with URLs, mentions,
    hashtags and special characters removed.
    """
    if not isinstance(text, str):
        text = str(text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    # Remove @mentions
    text = re.sub(r"@\w+", "", text)
    # Remove #hashtags (keep the word)
    text = re.sub(r"#", "", text)
    # Remove special characters except basic punctuation
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'-]", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()