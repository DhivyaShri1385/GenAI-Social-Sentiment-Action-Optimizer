"""
app.py  ―  AI-Powered Social Media Sentiment Analysis
with Intelligent Issue Prioritization and Adaptive Action Recommendation

Innovation:
  Issues are scored by THREE factors — Frequency, Severity, Business Impact.
  The system also predicts expected sentiment improvement for each fix,
  and simulates future outcomes via the Scenario Simulator.

All HTML is rendered HERE.  genai_engine.py returns only plain Python data.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from preprocessing import clean_text
from sentiment import analyze_sentiment
from issue_analyzer import prioritize_issues
from genai_engine import generate_ai_insights
from scenario_simulator import simulate_action

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="SentiScope AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# GLOBAL CSS
# ============================================================
st.markdown("""
<style>
/* Base */
body { font-family: 'Segoe UI', sans-serif; background:#0f172a; }

/* ── Sidebar ─────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#1e1b4b,#0f172a) !important;
}

/* ── Section headings ──────────────────────────────── */
.section-heading {
    font-size:1.25rem; font-weight:700;
    margin:1.8rem 0 0.8rem; color:#e2e8f0;
    border-left:4px solid #818cf8; padding-left:0.7rem;
}

/* ── Hero banner ──────────────────────────────────── */
.hero {
    background: linear-gradient(135deg,#4f46e5,#7c3aed);
    border-radius:18px; padding:2.2rem;
    text-align:center; margin-bottom:2rem;
    box-shadow:0 8px 40px rgba(79,70,229,0.35);
}
.hero-title  { font-size:2rem; font-weight:800; color:#fff; margin-bottom:.4rem; }
.hero-sub    { font-size:1rem; color:rgba(255,255,255,.82); }

/* ── Metric cards ─────────────────────────────────── */
.metric-row  { display:flex; gap:1rem; margin-bottom:1.5rem; flex-wrap:wrap; }
.metric-card {
    flex:1; min-width:150px;
    background:#1e293b; border-radius:14px;
    padding:1.4rem; text-align:center; border-top:4px solid;
}
.metric-card.positive { border-color:#10b981; }
.metric-card.negative { border-color:#ef4444; }
.metric-card.neutral  { border-color:#f59e0b; }
.metric-label {
    font-size:.72rem; font-weight:700; letter-spacing:.12em;
    text-transform:uppercase; color:#94a3b8; margin-bottom:.5rem;
}
.metric-value { font-size:2.2rem; font-weight:800; color:#f1f5f9; }
.metric-desc  { font-size:.78rem; color:#64748b; margin-top:.3rem; }

/* ── AI Summary card ──────────────────────────────── */
.ai-summary-card {
    background:linear-gradient(135deg,#1e1b4b,#312e81);
    border-radius:14px; padding:1.6rem; margin-bottom:1.5rem;
    border-left:5px solid #818cf8;
    box-shadow:0 4px 20px rgba(129,140,248,.15);
    color:#e2e8f0; font-size:1.05rem; line-height:1.7;
}

/* ── Priority card ────────────────────────────────── */
.priority-card {
    background:#1e293b; border-radius:12px;
    padding:1.2rem; margin-bottom:.8rem;
    border:1px solid #334155;
}
.priority-top {
    display:flex; justify-content:space-between;
    align-items:center; margin-bottom:.5rem;
}
.priority-issue { font-weight:700; font-size:1rem; color:#f1f5f9; }
.priority-badge {
    font-size:.72rem; font-weight:700;
    padding:.25rem .75rem; border-radius:20px; color:#fff;
}
.badge-critical { background:#7f1d1d; }
.badge-high     { background:#7c2d12; }
.badge-medium   { background:#78350f; }
.badge-low      { background:#14532d; }

.priority-reason { font-size:.82rem; color:#94a3b8; margin-bottom:.5rem; }
.priority-improve {
    font-size:.85rem; font-weight:600; color:#6ee7b7;
    background:rgba(16,185,129,.1); border-radius:6px;
    padding:.25rem .6rem; display:inline-block; margin-top:.3rem;
}

/* ── Score bar ────────────────────────────────────── */
.score-bar-wrap {
    background:#0f172a; border-radius:8px;
    height:8px; margin:.5rem 0;
}
.score-bar {
    background:linear-gradient(90deg,#818cf8,#6366f1);
    border-radius:8px; height:8px;
}

/* ── Insight card ─────────────────────────────────── */
.insight-card {
    background:linear-gradient(135deg,#0c4a6e,#0e7490);
    border-radius:14px; padding:1.6rem;
    display:flex; gap:1rem; margin-bottom:1.5rem;
    border:1px solid #155e75;
}
.insight-icon { font-size:2rem; flex-shrink:0; }
.insight-text { font-size:1rem; color:#e0f2fe; line-height:1.7; }

/* ── Recommendation card ──────────────────────────── */
.rec-card {
    display:flex; align-items:flex-start; gap:1rem;
    background:#1e293b; border-radius:12px;
    padding:1rem 1.2rem; margin-bottom:.7rem;
    border:1px solid #334155;
}
.rec-number {
    background:linear-gradient(135deg,#4f46e5,#7c3aed);
    color:#fff; font-weight:800; font-size:.9rem;
    min-width:2.2rem; height:2.2rem; border-radius:50%;
    display:flex; align-items:center; justify-content:center;
    flex-shrink:0;
}
.rec-body   { flex:1; }
.rec-action { font-size:.95rem; color:#e2e8f0; line-height:1.6; }
.rec-meta   {
    font-size:.78rem; color:#64748b; margin-top:.3rem;
    display:flex; gap:1rem; flex-wrap:wrap;
}
.rec-improve { color:#6ee7b7; font-weight:600; }
.rec-level   { color:#94a3b8; }

/* ── Scenario cards ───────────────────────────────── */
.scenario-before, .scenario-after {
    border-radius:12px; padding:1.2rem; text-align:center;
}
.scenario-before { background:#1e293b; border:1px solid #334155; }
.scenario-after  {
    background:linear-gradient(135deg,#064e3b,#065f46);
    border:1px solid #059669;
}
.scenario-big    { font-size:2.5rem; font-weight:800; color:#f1f5f9; }
.scenario-label  { font-size:.8rem; color:#94a3b8; margin-top:.3rem; }
.scenario-arrow  {
    font-size:2.5rem; display:flex; align-items:center;
    justify-content:center; color:#818cf8;
}

/* ── Post row ─────────────────────────────────────── */
.post-row {
    background:#1e293b; border-radius:8px;
    padding:.8rem 1rem; margin-bottom:.4rem;
    display:flex; gap:1rem; align-items:flex-start;
    border:1px solid #334155;
}
.post-badge {
    font-size:.7rem; font-weight:700; padding:.2rem .55rem;
    border-radius:12px; flex-shrink:0; white-space:nowrap;
}
.post-positive { background:#14532d; color:#6ee7b7; }
.post-negative { background:#7f1d1d; color:#fca5a5; }
.post-neutral  { background:#78350f; color:#fde68a; }
.post-text     { font-size:.88rem; color:#cbd5e1; line-height:1.5; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# SAMPLE DATASET
# ============================================================
DATASET = {
    "Electric Vehicles": [
        "EVs are the future of transportation — smooth, quiet and green.",
        "Charging stations are too rare; range anxiety is a real problem.",
        "Battery range is terrible. I worry I'll run out mid-trip.",
        "Love my electric car — performance is fantastic and the drive is so smooth.",
        "EVs are far too expensive for average families without subsidies.",
        "Great for reducing carbon emissions and fighting climate change.",
        "The driving experience is excellent — instant torque is incredible.",
        "Still worried about charging infrastructure in rural areas.",
        "Battery degradation over time is a serious concern for buyers.",
        "Government incentives are making EVs more affordable for many.",
        "Charging takes too long compared to filling petrol in 5 minutes.",
        "Electricity costs less than petrol — real savings every month.",
    ],
    "5G Technology": [
        "5G speeds are incredible — streaming 4K with zero buffering!",
        "I'm very worried about health risks from 5G radiation near homes.",
        "Network coverage in rural areas is still very poor and patchy.",
        "5G is revolutionising mobile connectivity and the IoT ecosystem.",
        "My 5G plan costs too much — not affordable for most people.",
        "Faster internet is great for remote work and video calls.",
        "Privacy concerns about 5G data collection are worrying me.",
        "5G rollout has been far slower than originally promised.",
        "5G enables amazing smart city applications and connected devices.",
        "Speed improvements are noticeable and impressive in city centres.",
        "Signal drops indoors — 5G penetration through walls is poor.",
        "Health concerns around towers are spreading fear in communities.",
    ],
    "Artificial Intelligence": [
        "AI is transforming every industry — it's an incredible revolution.",
        "I'm worried automation will cause massive job losses worldwide.",
        "AI productivity tools have made my workflow significantly faster.",
        "Bias in AI hiring systems is a serious and harmful problem.",
        "AI-generated art and content is genuinely creative and impressive.",
        "Privacy risks from AI data collection and profiling concern me greatly.",
        "AI in healthcare could help doctors and save many more lives.",
        "Urgent AI regulation is needed before it causes irreversible harm.",
        "AI assistants make my daily tasks so much easier and faster.",
        "Ethics of AI decision-making must be debated openly now.",
        "AI bias in facial recognition causes real harm to minorities.",
        "The productivity gains from AI tools are genuinely remarkable.",
    ],
    "Climate Change": [
        "We need urgent action on climate change — time is running out.",
        "Green energy transition is moving too slowly and costs too much.",
        "Renewable energy is the only sustainable path forward for humanity.",
        "Climate policies are hurting small businesses and rural communities.",
        "The scientific evidence for climate change is absolutely overwhelming.",
        "Carbon taxes are an effective tool but need to be fairer.",
        "Extreme weather events are becoming more frequent and destructive.",
        "Individual action alone cannot solve this — systemic change is needed.",
        "Solar and wind power costs have dropped — now very affordable.",
        "International cooperation on climate is absolutely essential now.",
        "Floods and wildfires are destroying communities and livelihoods.",
        "Renewable investment creates jobs while cutting emissions — win-win.",
    ],
    "Remote Work": [
        "Working from home has genuinely improved my work-life balance.",
        "Remote work makes spontaneous collaboration much harder for teams.",
        "I feel isolated and disconnected working remotely every day.",
        "No commute saves me two hours and significant money weekly.",
        "My productivity has actually increased significantly since going remote.",
        "It is very hard to separate home life from work life remotely.",
        "Remote work has opened global job opportunities I never had before.",
        "Mental health struggles are very common among remote workers.",
        "Flexible schedules are the biggest benefit of working remotely.",
        "Office culture and spontaneous creative ideas are being lost.",
        "Loneliness and isolation are real problems in remote environments.",
        "I love the flexibility — work from anywhere is life-changing.",
    ],
    "Cryptocurrency": [
        "Bitcoin is the future of decentralised, censorship-resistant finance.",
        "Crypto is dangerously volatile — I've seen friends lose everything.",
        "Blockchain technology has genuinely useful real-world applications.",
        "Crypto scams and rug pulls are causing enormous harm to investors.",
        "DeFi is genuinely disrupting and improving traditional banking.",
        "The environmental cost of Bitcoin mining is absolutely unacceptable.",
        "Crypto gives financial freedom to billions of unbanked people.",
        "Lack of regulation creates major risks for ordinary retail investors.",
        "NFTs have created exciting new digital economies for artists.",
        "Governments will eventually crack down and ban cryptocurrencies.",
        "Fraud and hacks are destroying trust in the entire crypto space.",
        "Volatility makes crypto useless as a medium of everyday exchange.",
    ],
}

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1.2rem 0;'>
        <div style='font-size:2.6rem;'>🧠</div>
        <div style='font-size:1.05rem; font-weight:700; color:#818cf8;'>SentiScope AI</div>
        <div style='font-size:.72rem; color:#64748b; margin-top:.3rem;'>
            Decision-Aware Sentiment Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "Navigate",
        [
            "🏠 Dashboard",
            "📊 Sentiment Analysis",
            "🔎 Issue Analysis",
            "🧠 GenAI Insights",
            "🚀 Action Recommendations",
            "🎮 Scenario Simulator",
        ],
        label_visibility="collapsed",
    )
    st.divider()

    selected_topic = st.selectbox(
        "Select Trending Topic",
        list(DATASET.keys())
    )
    analyze_btn = st.button("🔍 Analyse Now", use_container_width=True)

    st.divider()
    st.markdown(
        "<div style='font-size:.72rem; color:#475569; text-align:center;'>"
        "Innovation: Multi-Factor AI Priority Scoring<br>"
        "Frequency × Severity × Business Impact"
        "</div>",
        unsafe_allow_html=True,
    )

# ============================================================
# RUN ANALYSIS
# ============================================================
if analyze_btn or "results" not in st.session_state:
    raw_posts = DATASET.get(selected_topic, [])
    cleaned   = [clean_text(p) for p in raw_posts]
    results   = analyze_sentiment(cleaned)
    issues    = prioritize_issues(cleaned, selected_topic)

    st.session_state["results"]  = results
    st.session_state["issues"]   = issues
    st.session_state["topic"]    = selected_topic
    st.session_state["cleaned"]  = cleaned

    st.sidebar.success(f"✅ Analysis complete for {selected_topic}.")

results  = st.session_state.get("results",  {"positive":0,"negative":0,"neutral":0,"posts":[]})
issues   = st.session_state.get("issues",   [])
topic    = st.session_state.get("topic",    selected_topic)
cleaned  = st.session_state.get("cleaned",  [])

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def badge_cls(level: str) -> str:
    return {
        "CRITICAL": "badge-critical",
        "HIGH":     "badge-high",
        "MEDIUM":   "badge-medium",
        "LOW":      "badge-low",
    }.get(level, "badge-low")

def badge_emoji(level: str) -> str:
    return {
        "CRITICAL": "🔴",
        "HIGH":     "🟠",
        "MEDIUM":   "🟡",
        "LOW":      "🟢",
    }.get(level, "⚪")

def pct(count, total):
    return round(count / max(total, 1) * 100, 1)

# ============================================================
# PAGE: DASHBOARD
# ============================================================
if page == "🏠 Dashboard":
    st.markdown("<h1 style='color:#818cf8;'>🏠 Dashboard</h1>", unsafe_allow_html=True)
    st.caption(f"Active topic: **{topic}**")

    total = results["positive"] + results["negative"] + results["neutral"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📝 Total Posts",   total)
    col2.metric("✅ Positive",     f"{pct(results['positive'], total)}%")
    col3.metric("❌ Negative",     f"{pct(results['negative'], total)}%")
    col4.metric("➖ Neutral",      f"{pct(results['neutral'],  total)}%")

    st.divider()
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Sentiment Distribution")
        fig = px.pie(
            values=[results["positive"], results["negative"], results["neutral"]],
            names=["Positive", "Negative", "Neutral"],
            color_discrete_sequence=["#10b981", "#ef4444", "#f59e0b"],
            hole=0.4,
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)

    with c_right:
        st.subheader("Issue Priority Scores  (Multi-Factor)")
        if issues:
            ai = generate_ai_insights(results, issues, topic)
            pdata = ai["priority"][:6]
            df = pd.DataFrame(
                {
                    "Issue": [x["issue"] for x in pdata],
                    "Score": [x["score"] for x in pdata],
                    "Level": [x["level"] for x in pdata],
                }
            )
            color_map = {
                "CRITICAL": "#ef4444",
                "HIGH":     "#f97316",
                "MEDIUM":   "#eab308",
                "LOW":      "#22c55e",
            }
            fig2 = px.bar(
                df, x="Score", y="Issue", orientation="h",
                color="Level",
                color_discrete_map=color_map,
                range_x=[0, 1],
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Composite Priority Score",
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No issues detected.")

    # Innovation callout
    st.markdown("""
    <div style='
        background:linear-gradient(135deg,#1e1b4b,#312e81);
        border-radius:12px; padding:1.2rem 1.5rem;
        border-left:5px solid #818cf8; margin-top:1rem;
    '>
        <strong style='color:#a5b4fc;'>💡 Innovation Note</strong><br>
        <span style='color:#c7d2fe; font-size:.9rem;'>
        This system ranks issues using a composite score:
        <b>Frequency (30%) × Sentiment Severity (40%) × Business Impact (30%)</b>.
        Unlike basic systems that sort by complaint count, a low-frequency but
        high-severity issue (like a payment failure) can outrank a high-frequency
        but low-severity issue (like a UI colour preference).
        </span>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# PAGE: SENTIMENT ANALYSIS
# ============================================================
elif page == "📊 Sentiment Analysis":
    st.markdown("<h1 style='color:#818cf8;'>📊 Sentiment Analysis</h1>", unsafe_allow_html=True)
    st.caption(f"Topic: **{topic}**")

    total = results["positive"] + results["negative"] + results["neutral"]

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card positive">
            <div class="metric-label">Positive</div>
            <div class="metric-value">{pct(results['positive'], total)}%</div>
            <div class="metric-desc">Supportive opinions</div>
        </div>
        <div class="metric-card negative">
            <div class="metric-label">Negative</div>
            <div class="metric-value">{pct(results['negative'], total)}%</div>
            <div class="metric-desc">Critical opinions</div>
        </div>
        <div class="metric-card neutral">
            <div class="metric-label">Neutral</div>
            <div class="metric-value">{pct(results['neutral'], total)}%</div>
            <div class="metric-desc">Balanced opinions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    posts = results.get("posts", [])
    if posts:
        st.markdown("<div class='section-heading'>Post-Level Classification</div>", unsafe_allow_html=True)
        for p in posts:
            s = p.get("sentiment", "neutral")
            css = f"post-{s}"
            label = s.upper()
            st.markdown(f"""
            <div class="post-row">
                <span class="post-badge {css}">{label}</span>
                <span class="post-text">{p['text']}</span>
            </div>
            """, unsafe_allow_html=True)

# ============================================================
# PAGE: ISSUE ANALYSIS
# ============================================================
elif page == "🔎 Issue Analysis":
    st.markdown("<h1 style='color:#818cf8;'>🔎 Issue Analysis</h1>", unsafe_allow_html=True)
    st.caption(f"Topic: **{topic}**")

    if issues:
        df = pd.DataFrame(issues)
        df["Severity %"] = (df["severity"] * 100).round(1)
        df["Impact"]     = df["issue"].apply(
            lambda x: round(__import__("genai_engine").BUSINESS_IMPACT.get(x, 0.5) * 100, 0)
        )

        st.subheader("Issue Breakdown")
        st.dataframe(
            df[["issue", "count", "neg", "Severity %", "Impact"]].rename(
                columns={
                    "issue": "Issue", "count": "Mentions",
                    "neg": "Negative Mentions",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Severity vs Frequency")
        fig = px.scatter(
            df,
            x="count", y="severity",
            size="count", color="Severity %",
            text="issue",
            color_continuous_scale="RdYlGn_r",
            labels={"count": "Mentions", "severity": "Severity (0-1)"},
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run analysis first.")

# ============================================================
# PAGE: GENAI INSIGHTS
# ============================================================
elif page == "🧠 GenAI Insights":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">🧠 Decision-Aware AI Insights</div>
        <div class="hero-sub">
            Multi-Factor Issue Prioritization &amp; Adaptive Action Recommendation
        </div>
    </div>
    """, unsafe_allow_html=True)

    ai = generate_ai_insights(results, issues, topic)

    # ---- Sentiment overview ----
    st.markdown("<div class='section-heading'>📊 Public Opinion Overview</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card positive">
            <div class="metric-label">Positive</div>
            <div class="metric-value">{ai['positive']}%</div>
            <div class="metric-desc">Supportive opinions</div>
        </div>
        <div class="metric-card negative">
            <div class="metric-label">Negative</div>
            <div class="metric-value">{ai['negative']}%</div>
            <div class="metric-desc">Critical opinions</div>
        </div>
        <div class="metric-card neutral">
            <div class="metric-label">Neutral</div>
            <div class="metric-value">{ai['neutral']}%</div>
            <div class="metric-desc">Balanced opinions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---- Summary ----
    st.markdown("<div class='section-heading'>✨ AI-Generated Summary</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="ai-summary-card">✨&nbsp;&nbsp;{ai['summary']}</div>
    """, unsafe_allow_html=True)

    # ---- Priority cards ----
    st.markdown("<div class='section-heading'>🎯 Intelligent Issue Prioritization</div>", unsafe_allow_html=True)
    st.caption("Ranked by composite score: Frequency (30%) + Sentiment Severity (40%) + Business Impact (30%)")

    plist = ai["priority"]
    if plist:
        cols = st.columns(min(len(plist), 3))
        for idx, item in enumerate(plist):
            lvl   = item["level"]
            bclass = badge_cls(lvl)
            bemoji = badge_emoji(lvl)
            bar_w  = int(item["score"] * 100)

            with cols[idx % 3]:
                st.markdown(f"""
                <div class="priority-card">
                    <div class="priority-top">
                        <span class="priority-issue">{item['issue']}</span>
                        <span class="priority-badge {bclass}">{bemoji} {lvl}</span>
                    </div>
                    <div class="score-bar-wrap">
                        <div class="score-bar" style="width:{bar_w}%"></div>
                    </div>
                    <div class="priority-reason">{item['reason']}</div>
                    <span class="priority-improve">
                        📈 Fix → +{item['improvement']}% sentiment
                    </span>
                </div>
                """, unsafe_allow_html=True)

    # ---- Insight ----
    st.markdown("<div class='section-heading'>💡 Contextual AI Insight</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-icon">💡</div>
        <div class="insight-text">{ai['insight']}</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# PAGE: ACTION RECOMMENDATIONS
# ============================================================
elif page == "🚀 Action Recommendations":
    st.markdown("<h1 style='color:#818cf8;'>🚀 Adaptive Action Recommendations</h1>", unsafe_allow_html=True)
    st.caption(f"Topic: **{topic}**  ·  Ranked by expected impact")

    ai = generate_ai_insights(results, issues, topic)
    recs = ai["recommendations"]

    if recs:
        for rec in recs:
            bclass = badge_cls(rec["level"])
            bemoji = badge_emoji(rec["level"])
            st.markdown(f"""
            <div class="rec-card">
                <div class="rec-number">{rec['rank']:02d}</div>
                <div class="rec-body">
                    <div class="rec-action">{rec['action']}</div>
                    <div class="rec-meta">
                        <span class="rec-improve">
                            📈 Expected improvement: +{rec['improvement']}%
                        </span>
                        <span class="rec-level">
                            {bemoji} {rec['level']}  ·  Issue: {rec['issue']}
                        </span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No issues detected — run analysis first.")

# ============================================================
# PAGE: SCENARIO SIMULATOR
# ============================================================
elif page == "🎮 Scenario Simulator":
    st.markdown("<h1 style='color:#818cf8;'>🎮 Scenario Simulator</h1>", unsafe_allow_html=True)
    st.markdown("""
    <div style='
        background:#1e293b; border-radius:12px; padding:1rem 1.4rem;
        border:1px solid #334155; margin-bottom:1.5rem;
        color:#94a3b8; font-size:.92rem;
    '>
        <strong style='color:#a5b4fc;'>What is this?</strong>
        Unlike tools that only analyse the past, this simulator answers:
        <em>"What will happen to public sentiment if we fix this issue?"</em>
        Select an issue and intervention intensity to see the predicted outcome.
    </div>
    """, unsafe_allow_html=True)

    if not issues:
        st.info("Run analysis first to populate issues.")
    else:
        issue_names = [i["issue"] for i in issues]
        col_a, col_b = st.columns([2, 1])

        with col_a:
            sel_issue = st.selectbox("Choose issue to address", issue_names)
        with col_b:
            intensity = st.slider("Intervention intensity", 1, 10, 7,
                                  help="1 = minor tweak, 10 = complete resolution")

        if st.button("▶ Run Simulation", use_container_width=True):
            sim = simulate_action(results, sel_issue, intensity, issues)

            c1, c2, c3 = st.columns([2, 1, 2])

            with c1:
                st.markdown(f"""
                <div class="scenario-before">
                    <div style='font-size:.8rem; color:#94a3b8; margin-bottom:.5rem;'>
                        CURRENT STATE
                    </div>
                    <div class="scenario-big" style='color:#ef4444;'>
                        {sim['before_neg']}%
                    </div>
                    <div class="scenario-label">Negative sentiment</div>
                    <div class="scenario-big" style='color:#10b981; margin-top:.8rem;'>
                        {sim['before_pos']}%
                    </div>
                    <div class="scenario-label">Positive sentiment</div>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                st.markdown("""
                <div class="scenario-arrow">→</div>
                """, unsafe_allow_html=True)

            with c3:
                st.markdown(f"""
                <div class="scenario-after">
                    <div style='font-size:.8rem; color:#6ee7b7; margin-bottom:.5rem;'>
                        AFTER FIX
                    </div>
                    <div class="scenario-big" style='color:#fca5a5;'>
                        {sim['after_neg']}%
                    </div>
                    <div class="scenario-label">Negative sentiment</div>
                    <div class="scenario-big" style='color:#6ee7b7; margin-top:.8rem;'>
                        {sim['after_pos']}%
                    </div>
                    <div class="scenario-label">Positive sentiment</div>
                </div>
                """, unsafe_allow_html=True)

            # Gauge chart
            st.markdown("<br>", unsafe_allow_html=True)
            fig = go.Figure(go.Indicator(
                mode  = "gauge+number+delta",
                value = sim["after_pos"],
                delta = {"reference": sim["before_pos"], "increasing": {"color": "#10b981"}},
                title = {"text": "Positive Sentiment After Fix (%)", "font": {"color": "#e2e8f0"}},
                gauge = {
                    "axis":     {"range": [0, 100], "tickcolor": "#64748b"},
                    "bar":      {"color": "#6366f1"},
                    "bgcolor":  "#1e293b",
                    "steps": [
                        {"range": [0,  40], "color": "#450a0a"},
                        {"range": [40, 60], "color": "#451a03"},
                        {"range": [60, 100],"color": "#052e16"},
                    ],
                    "threshold": {
                        "line":  {"color": "#10b981", "width": 4},
                        "value": sim["after_pos"],
                    },
                },
                number = {"suffix": "%", "font": {"color": "#f1f5f9"}},
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=280,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Narrative
            conf_color = {"High":"#10b981","Medium":"#f59e0b","Low":"#ef4444"}.get(
                sim["confidence"], "#94a3b8"
            )
            st.markdown(f"""
            <div style='
                background:#1e293b; border-radius:12px;
                padding:1.1rem 1.4rem; border-left:4px solid {conf_color};
                margin-top:.5rem; color:#e2e8f0; font-size:.92rem; line-height:1.7;
            '>
                {sim['narrative']}
                <span style='
                    background:{conf_color}22; color:{conf_color};
                    border-radius:8px; padding:.2rem .6rem;
                    font-size:.78rem; font-weight:700; margin-left:.5rem;
                '>
                    Confidence: {sim['confidence']}
                </span>
            </div>
            """, unsafe_allow_html=True)