# genai_engine.py
"""
Multi-Factor AI Priority Engine
================================
Innovation:  Issues are NOT ranked by complaint count alone.
             Each issue is scored across THREE dimensions:

  1. Frequency Score  (30%) — how many posts mention it
  2. Severity Score   (40%) — how negative those posts are (0-1)
  3. Business Impact  (30%) — predefined criticality weight

  Priority Score = 0.30×F + 0.40×S + 0.30×B

Then, for each prioritized issue, the engine predicts
"Expected Sentiment Improvement %" if that issue were addressed.

Returns ONLY plain Python data — no HTML.
"""

# ---------------------------------------------------------------------------
# BUSINESS IMPACT WEIGHTS  (0-1 scale)
# Critical issues that can cause churn / legal / revenue damage score high.
# ---------------------------------------------------------------------------
BUSINESS_IMPACT = {
    # Electric Vehicles
    "Charging Infrastructure": 0.85,
    "Battery":                  0.75,
    "Cost":                     0.70,
    "Environment":              0.55,
    "Driving Experience":       0.50,
    # 5G
    "Network Coverage":         0.80,
    "Speed":                    0.70,
    "Health Concerns":          0.90,   # reputational / legal risk
    "Privacy":                  0.88,
    "Cost / Affordability":     0.65,
    # AI
    "Job Displacement":         0.85,
    "Bias":                     0.90,
    "Ethics":                   0.80,
    "AI Productivity":          0.40,
    # Climate
    "Policy":                   0.80,
    "Renewable Energy":         0.60,
    "Extreme Weather":          0.75,
    # Remote Work
    "Work-Life Balance":        0.70,
    "Collaboration":            0.60,
    "Mental Health":            0.85,
    # Crypto
    "Volatility":               0.75,
    "Fraud / Scam":             0.95,   # critical — direct user harm
    "Regulation":               0.80,
}

# ---------------------------------------------------------------------------
# ACTION TEMPLATES  — plain text, no HTML
# ---------------------------------------------------------------------------
ACTIONS = {
    "Charging Infrastructure": (
        "Expand public charging infrastructure and introduce fast-charging "
        "corridors along major highways."
    ),
    "Battery": (
        "Invest in next-generation battery R&D and improve range warranty "
        "guarantees for consumers."
    ),
    "Cost": (
        "Partner with governments to expand EV incentive programmes and "
        "introduce flexible financing options."
    ),
    "Environment": (
        "Launch transparent sustainability reporting and highlight "
        "lifecycle emissions advantages over ICE vehicles."
    ),
    "Driving Experience": (
        "Enhance vehicle performance software via OTA updates and expand "
        "test-drive programmes."
    ),
    "Network Coverage": (
        "Accelerate rural and suburban tower rollout to close connectivity gaps."
    ),
    "Speed": (
        "Prioritise mmWave deployment in urban centres and optimise "
        "spectrum allocation for peak performance."
    ),
    "Health Concerns": (
        "Commission independent health research and publish transparent "
        "findings to address public concerns."
    ),
    "Privacy": (
        "Introduce strict data minimisation policies, end-to-end encryption "
        "and independent privacy audits."
    ),
    "Cost / Affordability": (
        "Introduce tiered data plans and subsidised devices to improve "
        "accessibility for lower-income users."
    ),
    "Job Displacement": (
        "Establish AI reskilling programmes and work with governments on "
        "workforce transition policies."
    ),
    "Bias": (
        "Implement mandatory bias auditing of AI models before deployment "
        "and publish fairness metrics."
    ),
    "Ethics": (
        "Adopt an internal AI ethics board and engage proactively with "
        "regulatory bodies to shape responsible AI governance."
    ),
    "AI Productivity": (
        "Continue developing user-friendly AI tools and publish measurable "
        "productivity impact case studies."
    ),
    "Policy": (
        "Engage in international climate negotiations and advocate for "
        "science-based policy targets."
    ),
    "Renewable Energy": (
        "Increase investment in solar, wind and grid storage infrastructure "
        "to accelerate the clean energy transition."
    ),
    "Extreme Weather": (
        "Fund climate adaptation infrastructure and strengthen early-warning "
        "systems for extreme weather events."
    ),
    "Work-Life Balance": (
        "Set clear digital-disconnect norms and offer asynchronous work "
        "models to protect employee wellbeing."
    ),
    "Collaboration": (
        "Invest in collaboration tools and introduce structured virtual "
        "team rituals to maintain team cohesion."
    ),
    "Mental Health": (
        "Provide access to mental health resources, mandatory check-ins "
        "and virtual social events to combat isolation."
    ),
    "Volatility": (
        "Develop stablecoin-integrated products and provide users with "
        "clear risk education and portfolio tools."
    ),
    "Fraud / Scam": (
        "Deploy real-time fraud detection, improve user security education "
        "and introduce compensation schemes for verified victims."
    ),
    "Regulation": (
        "Proactively engage with regulators to shape balanced crypto "
        "legislation and self-regulatory standards."
    ),
}


# ---------------------------------------------------------------------------
# HELPER: normalise a list of values to 0-1 range
# ---------------------------------------------------------------------------
def _normalise(values: list) -> list:
    min_v = min(values) if values else 0
    max_v = max(values) if values else 1
    span  = max_v - min_v or 1
    return [(v - min_v) / span for v in values]


# ---------------------------------------------------------------------------
# MAIN ENGINE FUNCTION
# ---------------------------------------------------------------------------
def generate_ai_insights(sentiment_data: dict, issues: list, topic: str) -> dict:
    """
    Parameters
    ----------
    sentiment_data : dict
        {"positive": int, "negative": int, "neutral": int, "posts": [...]}
    issues : list of dicts
        Each dict: {"issue": str, "count": int, "neg": int, "severity": float}
    topic : str
        The trending topic label.

    Returns
    -------
    dict with keys:
        positive        float  — positive %
        negative        float  — negative %
        neutral         float  — neutral %
        overall_label   str    — "positive" / "negative" / "mixed"
        summary         str    — plain-text summary
        priority        list   — ranked issue dicts (see below)
        insight         str    — plain-text contextual insight
        recommendations list   — list of plain-text action strings

    Each item in priority:
        {
          "issue":       str,
          "count":       int,
          "severity":    float,      # 0-1
          "impact":      float,      # 0-1
          "score":       float,      # composite 0-1
          "level":       str,        # "CRITICAL" / "HIGH" / "MEDIUM" / "LOW"
          "action":      str,        # recommended action (plain text)
          "improvement": float,      # expected sentiment improvement %
          "reason":      str,        # plain-text explanation
        }
    """

    # ------------------------------------------------------------------
    # 1. SENTIMENT PERCENTAGES
    # ------------------------------------------------------------------
    total = (
        sentiment_data.get("positive", 0)
        + sentiment_data.get("negative", 0)
        + sentiment_data.get("neutral",  0)
    )

    if total == 0:
        return {
            "positive":      0.0,
            "negative":      0.0,
            "neutral":       0.0,
            "overall_label": "unknown",
            "summary":       "No data available for analysis.",
            "priority":      [],
            "insight":       "Insufficient data to generate insights.",
            "recommendations": [],
        }

    pos_pct = round(sentiment_data.get("positive", 0) / total * 100, 1)
    neg_pct = round(sentiment_data.get("negative", 0) / total * 100, 1)
    neu_pct = round(sentiment_data.get("neutral",  0) / total * 100, 1)

    if pos_pct > neg_pct + 10:
        overall_label = "predominantly positive"
    elif neg_pct > pos_pct + 10:
        overall_label = "predominantly negative"
    elif abs(pos_pct - neg_pct) <= 5:
        overall_label = "evenly divided"
    else:
        overall_label = "mixed"

    summary = (
        f"Public opinion toward {topic} is {overall_label}, "
        f"with {pos_pct}% positive, {neg_pct}% negative "
        f"and {neu_pct}% neutral sentiment."
    )

    # ------------------------------------------------------------------
    # 2. MULTI-FACTOR PRIORITY SCORING
    # ------------------------------------------------------------------
    if not issues:
        return {
            "positive":        pos_pct,
            "negative":        neg_pct,
            "neutral":         neu_pct,
            "overall_label":   overall_label,
            "summary":         summary,
            "priority":        [],
            "insight":         (
                f"No specific issues were detected in public discussions "
                f"about {topic} at this time."
            ),
            "recommendations": [],
        }

    # Normalise frequency counts to 0-1
    counts    = [i["count"] for i in issues]
    norm_freq = _normalise(counts)

    priority = []
    for idx, issue_dict in enumerate(issues):
        issue    = issue_dict["issue"]
        count    = issue_dict["count"]
        severity = issue_dict["severity"]          # already 0-1
        impact   = BUSINESS_IMPACT.get(issue, 0.5) # 0-1
        freq     = norm_freq[idx]                  # 0-1

        # Composite score  (weights: Freq 30%, Severity 40%, Impact 30%)
        score = round(0.30 * freq + 0.40 * severity + 0.30 * impact, 3)

        # Priority level
        if score >= 0.70:
            level = "CRITICAL"
        elif score >= 0.50:
            level = "HIGH"
        elif score >= 0.30:
            level = "MEDIUM"
        else:
            level = "LOW"

        # Expected sentiment improvement if issue is fixed
        # Formula: score × neg_pct × 0.45  (capped at 35%)
        improvement = round(
            min(score * neg_pct * 0.45, 35.0), 1
        )

        action = ACTIONS.get(
            issue,
            f"Investigate and address public concerns related to {issue}."
        )

        reason = (
            f"Frequency: {count} mentions | "
            f"Severity: {int(severity * 100)}% negative | "
            f"Business Impact: {int(impact * 100)}/100"
        )

        priority.append(
            {
                "issue":       issue,
                "count":       count,
                "severity":    severity,
                "impact":      impact,
                "score":       score,
                "level":       level,
                "action":      action,
                "improvement": improvement,
                "reason":      reason,
            }
        )

    # Re-sort by composite score (highest first)
    priority.sort(key=lambda x: x["score"], reverse=True)

    # ------------------------------------------------------------------
    # 3. CONTEXTUAL INSIGHT
    # ------------------------------------------------------------------
    top = priority[0]
    insight = (
        f"The highest-priority issue is '{top['issue']}' with a composite "
        f"priority score of {int(top['score'] * 100)}/100 — driven by "
        f"{int(top['severity']*100)}% negative sentiment and a business "
        f"impact rating of {int(top['impact']*100)}/100. Addressing this "
        f"issue is estimated to improve public sentiment by up to "
        f"+{top['improvement']}%."
    )

    # ------------------------------------------------------------------
    # 4. RANKED RECOMMENDATIONS  (plain text only)
    # ------------------------------------------------------------------
    recommendations = [
        {
            "rank":        i + 1,
            "issue":       item["issue"],
            "action":      item["action"],
            "improvement": item["improvement"],
            "level":       item["level"],
        }
        for i, item in enumerate(priority)
    ]

    return {
        "positive":        pos_pct,
        "negative":        neg_pct,
        "neutral":         neu_pct,
        "overall_label":   overall_label,
        "summary":         summary,
        "priority":        priority,
        "insight":         insight,
        "recommendations": recommendations,
    }