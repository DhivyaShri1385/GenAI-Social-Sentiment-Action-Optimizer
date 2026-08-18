# sentiment.py
"""
Rule-based sentiment classifier.
Returns per-post labels and aggregate counts.
"""

POSITIVE_WORDS = {
    "great", "good", "love", "excellent", "amazing", "wonderful",
    "fantastic", "awesome", "best", "beautiful", "happy", "enjoy",
    "helpful", "perfect", "positive", "efficient", "innovative",
    "revolutionary", "incredible", "smooth", "impressive", "affordable",
    "effective", "fast", "reliable", "benefit", "improve", "clean",
    "safe", "easy", "excited", "future", "sustainable", "opportunity",
    "support", "encouraging", "promising", "productive", "success",
    "convenient", "comfortable", "powerful", "exciting", "thrilled",
}

NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "awful", "poor", "worst", "hate",
    "angry", "disappoint", "frustrate", "fail", "failure", "problem",
    "issue", "concern", "worry", "risk", "danger", "slow", "expensive",
    "costly", "broken", "difficult", "hard", "complex", "confuse",
    "annoying", "useless", "unreliable", "bug", "error", "crash",
    "loss", "lost", "afraid", "scared", "negative", "threat", "harmful",
    "damage", "insufficient", "lack", "missing", "urgent", "crisis",
    "anxiety", "rare", "limit", "restrict", "inadequate", "isolated",
}

INTENSIFIERS = {"very", "extremely", "so", "really", "absolutely", "quite"}


def _score_text(text: str) -> float:
    """
    Return a sentiment score.
    Positive value → positive; negative value → negative.
    """
    words = text.lower().split()
    score = 0.0
    multiplier = 1.0

    for word in words:
        if word in INTENSIFIERS:
            multiplier = 1.6
            continue
        clean = word.strip(".,!?'-")
        if clean in POSITIVE_WORDS:
            score += 1.0 * multiplier
        elif clean in NEGATIVE_WORDS:
            score -= 1.2 * multiplier   # negative weighted slightly higher
        multiplier = 1.0

    return score


def analyze_sentiment(texts: list) -> dict:
    """
    Analyse a list of cleaned text strings.

    Returns:
        {
          "positive": int,
          "negative": int,
          "neutral":  int,
          "posts":    [{"text": str, "sentiment": str, "score": float}, ...]
        }
    """
    posts = []
    pos_count = neg_count = neu_count = 0

    for text in texts:
        score = _score_text(text)
        if score > 0.5:
            label = "positive"
            pos_count += 1
        elif score < -0.5:
            label = "negative"
            neg_count += 1
        else:
            label = "neutral"
            neu_count += 1

        posts.append({"text": text, "sentiment": label, "score": round(score, 2)})

    return {
        "positive": pos_count,
        "negative": neg_count,
        "neutral":  neu_count,
        "posts":    posts,
    }