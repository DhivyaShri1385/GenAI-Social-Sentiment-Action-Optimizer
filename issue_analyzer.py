# issue_analyzer.py
"""
Issue extraction with per-issue sentiment severity scoring.

For each issue we track:
  - frequency   : how many posts mention it
  - neg_count   : how many of those posts are negative
  - severity    : 0-1 score (neg_count / frequency)

This data feeds the multi-factor prioritization in genai_engine.py.
"""

# ---------------------------------------------------------------------------
# ISSUE KEYWORD MAP
# Each issue maps to a set of trigger keywords.
# ---------------------------------------------------------------------------
ISSUE_KEYWORDS = {
    # --- Electric Vehicles ---
    "Charging Infrastructure": {
        "charging", "charger", "charge", "station", "plug", "outlet",
        "fast charge", "infrastructure", "range anxiety",
    },
    "Battery": {
        "battery", "range", "capacity", "drain", "cell", "lithium",
        "degrade", "degradation",
    },
    "Cost": {
        "expensive", "price", "cost", "afford", "cheap", "pricing",
        "budget", "incentive", "subsidy", "tax credit",
    },
    "Environment": {
        "environment", "emission", "carbon", "green", "sustainable",
        "pollution", "climate", "eco", "clean energy",
    },
    "Driving Experience": {
        "drive", "driving", "performance", "smooth", "handle",
        "acceleration", "speed", "quiet", "noise",
    },
    # --- 5G Technology ---
    "Network Coverage": {
        "coverage", "signal", "dead zone", "rural", "reception",
        "network", "connectivity", "reach",
    },
    "Speed": {
        "speed", "fast", "slow", "latency", "bandwidth", "mbps",
        "gbps", "streaming", "lag",
    },
    "Health Concerns": {
        "health", "radiation", "safe", "safety", "cancer", "wave",
        "harmful", "risk", "exposure",
    },
    "Privacy": {
        "privacy", "data", "surveillance", "spy", "track", "monitor",
        "personal", "security breach",
    },
    "Cost / Affordability": {
        "price", "plan", "expensive", "cheap", "affordable", "fee",
        "subscription", "bill",
    },
    # --- AI ---
    "Job Displacement": {
        "job", "employment", "unemploy", "automation", "replace",
        "layoff", "work", "career",
    },
    "Bias": {
        "bias", "unfair", "discriminat", "prejudice", "skew",
        "inequality",
    },
    "Ethics": {
        "ethics", "moral", "regulation", "law", "governance",
        "accountability", "transparent",
    },
    "AI Productivity": {
        "helpful", "productive", "efficient", "assist", "tool",
        "creative", "automate", "benefit",
    },
    # --- Climate Change ---
    "Policy": {
        "policy", "regulation", "government", "law", "agreement",
        "treaty", "legislation",
    },
    "Renewable Energy": {
        "solar", "wind", "renewable", "clean energy", "green",
        "hydro", "geothermal",
    },
    "Extreme Weather": {
        "flood", "drought", "wildfire", "hurricane", "storm",
        "disaster", "heat wave",
    },
    # --- Remote Work ---
    "Work-Life Balance": {
        "balance", "flexible", "schedule", "family", "burnout",
        "overtime",
    },
    "Collaboration": {
        "team", "collaborate", "meeting", "communication", "remote",
        "colleague",
    },
    "Mental Health": {
        "lonely", "isolat", "mental health", "anxiety", "stress",
        "wellbeing", "disconnect",
    },
    # --- Cryptocurrency ---
    "Volatility": {
        "volatile", "crash", "drop", "pump", "dump", "risk",
        "unstable", "speculate",
    },
    "Fraud / Scam": {
        "scam", "fraud", "hack", "steal", "rug pull", "ponzi",
        "phishing",
    },
    "Regulation": {
        "regulate", "ban", "government", "SEC", "law", "legal",
        "compliance",
    },
}

# ---------------------------------------------------------------------------
# NEGATIVE SIGNAL WORDS  (used for per-issue severity scoring)
# ---------------------------------------------------------------------------
NEG_SIGNALS = {
    "bad", "terrible", "awful", "poor", "hate", "disappoint", "fail",
    "problem", "issue", "concern", "worry", "risk", "broken", "difficult",
    "slow", "expensive", "harmful", "danger", "fraud", "scam", "bug",
    "angry", "annoying", "crash", "error", "inadequate", "insufficient",
    "frustrated", "useless", "unreliable", "lost", "isolat", "lonely",
}


def _is_negative(text: str) -> bool:
    words = set(text.lower().split())
    return bool(words & NEG_SIGNALS)


def prioritize_issues(posts: list, topic: str) -> list:
    """
    Extract issues from a list of cleaned post strings.

    Parameters:
        posts (list of str): cleaned post texts
        topic (str): current topic (used for context only)

    Returns:
        list of dicts:
          {
            "issue":    str,
            "count":    int,         # total mentions
            "neg":      int,         # negative mentions
            "severity": float,       # neg / count  (0-1)
          }
        Sorted by count descending.
    """
    issue_data: dict = {}

    for post in posts:
        post_lower = post.lower()
        is_neg = _is_negative(post_lower)

        for issue, keywords in ISSUE_KEYWORDS.items():
            matched = any(kw in post_lower for kw in keywords)
            if matched:
                if issue not in issue_data:
                    issue_data[issue] = {"count": 0, "neg": 0}
                issue_data[issue]["count"] += 1
                if is_neg:
                    issue_data[issue]["neg"] += 1

    result = []
    for issue, data in issue_data.items():
        count = data["count"]
        neg   = data["neg"]
        result.append(
            {
                "issue":    issue,
                "count":    count,
                "neg":      neg,
                "severity": round(neg / count, 2) if count > 0 else 0.0,
            }
        )

    # Sort by count descending
    result.sort(key=lambda x: x["count"], reverse=True)
    return result