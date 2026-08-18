# scenario_simulator.py
"""
Scenario Simulator
==================
Answers: "What if we fix issue X with intensity Y?"

Returns a plain-text prediction — no HTML.
The caller (app.py) renders it as styled cards.
"""

from genai_engine import BUSINESS_IMPACT


def simulate_action(
    sentiment_data: dict,
    issue: str,
    intensity: int,          # 1-10
    issues_list: list = None
) -> dict:
    """
    Predict the sentiment shift if 'issue' is addressed at 'intensity' level.

    Parameters
    ----------
    sentiment_data : dict   {"positive": int, "negative": int, "neutral": int}
    issue          : str    Name of the issue being fixed
    intensity      : int    1 (minor tweak) → 10 (complete resolution)
    issues_list    : list   Full list of issue dicts from issue_analyzer
                            (used to get severity; optional)

    Returns
    -------
    dict:
        {
          "before_pos":  float,   # current positive %
          "before_neg":  float,   # current negative %
          "after_pos":   float,   # predicted positive %
          "after_neg":   float,   # predicted negative %
          "delta":       float,   # improvement in positive points
          "confidence":  str,     # "High" / "Medium" / "Low"
          "narrative":   str,     # plain-text explanation
        }
    """
    total = (
        sentiment_data.get("positive", 0)
        + sentiment_data.get("negative", 0)
        + sentiment_data.get("neutral",  0)
    )
    if total == 0:
        return {
            "before_pos": 0,
            "before_neg": 0,
            "after_pos":  0,
            "after_neg":  0,
            "delta":      0,
            "confidence": "Low",
            "narrative":  "No data available to simulate.",
        }

    before_pos = round(sentiment_data.get("positive", 0) / total * 100, 1)
    before_neg = round(sentiment_data.get("negative", 0) / total * 100, 1)

    # ---- Base improvement estimate ----
    business_impact = BUSINESS_IMPACT.get(issue, 0.5)   # 0-1
    intensity_factor = intensity / 10.0                   # 0.1-1.0

    # Retrieve severity if available
    severity = 0.6  # default
    if issues_list:
        for item in issues_list:
            if item["issue"] == issue:
                severity = item.get("severity", 0.6)
                break

    # Estimated improvement: driven by how bad the issue is and how hard we fix it
    # Max possible = 35 percentage points (bounded by current negative %)
    raw_delta = (
        business_impact * 0.40
        + severity      * 0.35
        + intensity_factor * 0.25
    ) * before_neg * 0.75

    delta = round(min(raw_delta, before_neg * 0.80), 1)

    after_pos = round(min(before_pos + delta, 99.0), 1)
    after_neg = round(max(before_neg - delta, 1.0),  1)

    # Confidence level
    if intensity >= 7 and business_impact >= 0.7:
        confidence = "High"
    elif intensity >= 4:
        confidence = "Medium"
    else:
        confidence = "Low"

    # ---- Plain-text narrative ----
    narrative = (
        f"If '{issue}' is addressed at intensity level {intensity}/10, "
        f"the model estimates a +{delta}% improvement in positive sentiment. "
        f"Positive sentiment would shift from {before_pos}% to {after_pos}%, "
        f"while negative sentiment would drop from {before_neg}% to {after_neg}%. "
        f"Prediction confidence: {confidence}."
    )

    return {
        "before_pos": before_pos,
        "before_neg": before_neg,
        "after_pos":  after_pos,
        "after_neg":  after_neg,
        "delta":      delta,
        "confidence": confidence,
        "narrative":  narrative,
    }