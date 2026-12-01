import os
from decimal import Decimal

import altair as alt
import pandas as pd
import streamlit as st
from databricks import sql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config

# Databricks SDK & Config (uses the App service principal in production)
cfg = Config()
w = WorkspaceClient()

GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID", "01f1e8bb7e111fc1aecebf304c663fed")
SQL_WAREHOUSE_ID = os.getenv("SQL_WAREHOUSE_ID")
CS = "ipl2027.main"

st.set_page_config(page_title="IPL 2027 Auction Intelligence", page_icon="🏏", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(90deg, #0b1f4b 0%, #1f4fa8 65%, #f2a900 100%);
       color: #ffffff; padding: 1.1rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {color: #ffffff; font-size: 1.75rem; margin: 0; padding: 0;}
.hero p {color: #e8eefc; margin: 0.3rem 0 0 0; font-size: 0.95rem;}
div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #e3e8f2; border-radius: 12px;
       padding: 0.7rem 0.9rem; box-shadow: 0 1px 3px rgba(11, 31, 75, 0.06);}
.team-card {border: 1px solid #e3e8f2; border-left: 6px solid #f2a900; border-radius: 12px;
       padding: 0.75rem 0.9rem; background: #ffffff; margin: 0.4rem 0 0.8rem 0;}
.team-card h4 {margin: 0 0 0.35rem 0; color: #0b1f4b; font-size: 1.05rem;}
.team-card .row {display: flex; justify-content: space-between; font-size: 0.9rem; color: #0b1f4b;}
.team-card .need {color: #5a6478; font-size: 0.85rem; margin-top: 0.4rem;}
.badge {display: inline-block; padding: 0.1rem 0.55rem; border-radius: 999px; font-size: 0.8rem;
       font-weight: 600; color: #ffffff;}
.badge-RETAINED {background: #1f4fa8;} .badge-TRADED {background: #8a4fff;}
.badge-RETIRED {background: #6b7280;} .badge-AVAILABLE {background: #16a34a;}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>🏏 IPL 2027 Auction Intelligence</h1>'
    "<p>Post-retention data (BCCI update, Nov 18 2026) · Auction Dec 16 2026, Goa · "
    "Recommendations include only auction-eligible players</p></div>",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ data access
@st.cache_data(ttl=600, show_spinner=False)
def query_gold(sql_text: str, params: dict | None = None) -> pd.DataFrame:
    """Run SQL on the app's SQL warehouse. Values are passed as named parameters, never formatted into SQL."""
    if not SQL_WAREHOUSE_ID:
        return pd.DataFrame()
    host = cfg.host.replace("https://", "").replace("http://", "")
    with sql.connect(
        server_hostname=host,
        http_path=f"/sql/1.0/warehouses/{SQL_WAREHOUSE_ID}",
        credentials_provider=lambda: cfg.authenticate,
        _use_arrow_native_complex_types=False,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text, parameters=params or None)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
    df = pd.DataFrame([tuple(r) for r in rows], columns=cols)
    for c in df.columns:  # DECIMAL -> float so charts and number formats work
        if df[c].map(lambda v: isinstance(v, Decimal)).any():
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


FRANCHISE_SQL = f"""
SELECT team_code, team_name, retained_count, retained_overseas, total_spent_cr,
       remaining_purse_cr, open_slots, open_overseas_slots, primary_auction_need
FROM {CS}.dim_franchises_2027
ORDER BY remaining_purse_cr DESC"""

POOL_SQL = f"""
SELECT player_name, COALESCE(NULLIF(role, '--'), 'Unknown') AS role, country, is_overseas, is_new_face,
       ipl_2026_team, batting_style, bowling_style, last_ipl_season,
       career_balls_faced, career_runs, career_bat_strike_rate,
       career_balls_bowled, career_wickets, career_economy
FROM {CS}.gold_player_pool_2027
WHERE is_auction_eligible = TRUE
ORDER BY player_name"""

AVAILABILITY_SQL = f"""
SELECT full_name, cricsheet_name, current_2027_team, is_overseas, auction_status, is_auction_eligible, status_note
FROM {CS}.dim_player_availability_2027
ORDER BY full_name"""

BOWL_SQL = f"""
SELECT p.player_name, p.country, p.is_overseas, COALESCE(NULLIF(p.role, '--'), 'Unknown') AS role,
       SUM(b.legal_balls_bowled) AS balls, SUM(b.wickets_taken) AS wickets,
       ROUND(SUM(b.runs_conceded) * 6.0 / NULLIF(SUM(b.legal_balls_bowled), 0), 2) AS economy,
       ROUND(SUM(b.legal_balls_bowled) * 1.0 / NULLIF(SUM(b.wickets_taken), 0), 1) AS bowling_sr
FROM {CS}.gold_bowler_phase_metrics b
JOIN {CS}.gold_player_pool_2027 p ON b.cricsheet_name = p.cricsheet_name
WHERE p.is_auction_eligible = TRUE
  AND (:phase = 'All' OR b.match_phase = :phase)
  AND (:pitch = 'All' OR b.pitch_type = :pitch)
  AND b.season_id BETWEEN :season_from AND :season_to
GROUP BY p.player_name, p.country, p.is_overseas, COALESCE(NULLIF(p.role, '--'), 'Unknown')
HAVING SUM(b.legal_balls_bowled) >= :min_balls
ORDER BY economy ASC
LIMIT 25"""

BAT_SQL = f"""
SELECT p.player_name, p.country, p.is_overseas, COALESCE(NULLIF(p.role, '--'), 'Unknown') AS role,
       SUM(b.legal_balls_faced) AS balls, SUM(b.total_runs_scored) AS runs, SUM(b.boundary_count) AS boundaries,
       ROUND(SUM(b.total_runs_scored) * 100.0 / NULLIF(SUM(b.legal_balls_faced), 0), 1) AS strike_rate,
       ROUND(SUM(b.boundary_count) * 100.0 / NULLIF(SUM(b.legal_balls_faced), 0), 1) AS boundary_pct
FROM {CS}.gold_batter_phase_metrics b
JOIN {CS}.gold_player_pool_2027 p ON b.cricsheet_name = p.cricsheet_name
WHERE p.is_auction_eligible = TRUE
  AND (:phase = 'All' OR b.match_phase = :phase)
  AND (:pitch = 'All' OR b.pitch_type = :pitch)
  AND b.season_id BETWEEN :season_from AND :season_to
GROUP BY p.player_name, p.country, p.is_overseas, COALESCE(NULLIF(p.role, '--'), 'Unknown')
HAVING SUM(b.legal_balls_faced) >= :min_balls
ORDER BY strike_rate DESC
LIMIT 25"""


def safe_query(sql_text: str, params: dict | None = None) -> pd.DataFrame:
    try:
        return query_gold(sql_text, params)
    except Exception as exc:  # show a friendly message instead of a stack trace
        st.error(f"Could not load data from `{CS}`: {exc}")
        return pd.DataFrame()


def download(df: pd.DataFrame, file_name: str, key: str) -> None:
    st.download_button("⬇ Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=file_name,
                       mime="text/csv", key=key)

# --- Helper: Multi-Turn Conversation with Genie Space ---
def send_to_genie(prompt: str) -> dict:
    conv_id = st.session_state.get("genie_conversation_id")
    if not conv_id:
        msg = w.genie.start_conversation_and_wait(
            space_id=GENIE_SPACE_ID,
            content=prompt
        )
        st.session_state["genie_conversation_id"] = msg.conversation_id
    else:
        msg = w.genie.create_message_and_wait(
            space_id=GENIE_SPACE_ID,
            conversation_id=conv_id,
            content=prompt
        )

    texts, queries, tables, suggestions = [], [], [], []
    for att in (msg.attachments or []):
        if att.text and att.text.content:
            texts.append(att.text.content)
        if att.query and att.query.query:
            if att.query.description:
                texts.append(f"_{att.query.description}_")
            queries.append(att.query.query)
            if SQL_WAREHOUSE_ID:
                try:
                    df_out = query_gold(att.query.query)
                    if not df_out.empty:
                        tables.append(df_out)
                except Exception as exc:
                    texts.append(f"_SQL preview note: {exc}_")
        sq = getattr(att, "suggested_questions", None)
        if sq is not None and getattr(sq, "questions", None):
            suggestions.extend(sq.questions)
    return {"texts": texts, "queries": queries, "tables": tables, "suggestions": suggestions[:3]}


def render_answer(item: dict, idx: int) -> None:
    for t in item.get("texts", []):
        st.markdown(t)
    for j, df_t in enumerate(item.get("tables", [])):
        st.dataframe(df_t, width="stretch", hide_index=True)
        download(df_t, f"genie_answer_{idx}_{j}.csv", key=f"dl_genie_{idx}_{j}")
    for q in item.get("queries", []):
        with st.expander("🔍 SQL generated by Genie"):
            st.code(q, language="sql")
    sugg = item.get("suggestions", [])
    if sugg:
        st.caption("Suggested next questions")
        cols = st.columns(len(sugg))
        for k, s in enumerate(sugg):
            if cols[k].button(s, key=f"sugg_{idx}_{k}", width="stretch"):
                st.session_state["queued_prompt"] = s
                st.rerun()

# ------------------------------------------------------------------ load shared data
if not SQL_WAREHOUSE_ID:
    st.info("Attach your SQL warehouse (`sql-warehouse`) in the app's resources to show live data.")

df_fr = safe_query(FRANCHISE_SQL)
df_pool = safe_query(POOL_SQL)

# ------------------------------------------------------------------ KPI row
if not df_fr.empty:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total auction purse", f"₹{df_fr['remaining_purse_cr'].sum():.2f} Cr")
    k2.metric("Open squad slots", int(df_fr["open_slots"].sum()))
    k3.metric("Open overseas slots", int(df_fr["open_overseas_slots"].sum()))
    k4.metric("Auction-eligible players", len(df_pool) if not df_pool.empty else "–")
    lead = df_fr.iloc[0]
    k5.metric("Biggest purse", f"{lead['team_code']} · ₹{lead['remaining_purse_cr']:.2f} Cr")

# ------------------------------------------------------------------ sidebar: franchise + quick prompts
with st.sidebar:
    st.header("Scouting desk")
    teams = df_fr["team_code"].tolist() if not df_fr.empty else []
    team = st.selectbox("Franchise", teams, index=0 if teams else None, placeholder="No franchise data")

    if team and not df_fr.empty:
        r = df_fr[df_fr["team_code"] == team].iloc[0]
        st.markdown(
            f'<div class="team-card"><h4>{r["team_name"]} ({r["team_code"]})</h4>'
            f'<div class="row"><span>Remaining purse</span><b>₹{r["remaining_purse_cr"]:.2f} Cr</b></div>'
            f'<div class="row"><span>Open slots</span><b>{int(r["open_slots"])}</b></div>'
            f'<div class="row"><span>Open overseas slots</span><b>{int(r["open_overseas_slots"])}</b></div>'
            f'<div class="row"><span>Retained</span><b>{int(r["retained_count"])}</b></div>'
            f'<div class="need">Primary need: {r["primary_auction_need"]}</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Quick prompts")
    st.caption("Answers appear in the Genie Chat tab.")
    if team and st.button(f"📋 Best auction targets for {team}", width="stretch"):
        st.session_state["queued_prompt"] = (
            f"Check {team}'s remaining purse, open slots and open overseas slots. Recommend the best 2027 auction "
            f"targets that are auction-eligible (is_auction_eligible = TRUE) and match {team}'s primary auction need, "
            f"with phase performance stats."
        )
    if st.button("🎯 Top eligible death bowlers", width="stretch"):
        st.session_state["queued_prompt"] = (
            "Rank the top 5 auction-eligible bowlers (is_auction_eligible = TRUE) by Death-over economy rate, "
            "minimum 60 legal balls."
        )
    if st.button("🔥 Best eligible flat-pitch finishers", width="stretch"):
        st.session_state["queued_prompt"] = (
            "Which auction-eligible batters (is_auction_eligible = TRUE) have the highest Death-over strike rate "
            "on Batting Paradise pitches, minimum 60 legal balls faced?"
        )
    if st.button("🔒 Why are star players locked?", width="stretch"):
        st.session_state["queued_prompt"] = (
            "Why are Bumrah, Kohli, Hardik, Pant, Rashid and Dhoni not in the 2027 auction?"
        )
    st.divider()
    if st.button("🔄 Reset Genie chat", width="stretch"):
        st.session_state["genie_conversation_id"] = None
        st.session_state["chat_history"] = []
        st.rerun()

# ------------------------------------------------------------------ tabs
tab_chat, tab_fr, tab_scout, tab_locked = st.tabs(
    ["🤖 Genie Chat", "💰 Franchise Board", "🔎 Player Scout", "🔒 Locked Players"]
)

# ---- Genie Chat
with tab_chat:
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    history_box = st.container(height=560, border=True)
    with history_box:
        if not st.session_state["chat_history"]:
            st.markdown(
                "**Ask anything about the 2027 auction.** Try a quick prompt in the sidebar, or ask e.g. "
                "*“Best eligible overseas spinners for RR in the middle overs”*."
            )
        for i, item in enumerate(st.session_state["chat_history"]):
            with st.chat_message(item["role"]):
                render_answer(item, i)

    user_input = st.chat_input("Ask about eligible players, phase stats, availability or franchise purses...")
    prompt_to_run = user_input or st.session_state.pop("queued_prompt", None)

    if prompt_to_run:
        st.session_state["chat_history"].append({"role": "user", "texts": [prompt_to_run]})
        with history_box:
            with st.chat_message("user"):
                st.markdown(prompt_to_run)
            with st.chat_message("assistant"):
                with st.spinner("Genie is analysing the Gold tables..."):
                    try:
                        result = send_to_genie(prompt_to_run)
                        st.session_state["chat_history"].append({"role": "assistant", **result})
                    except Exception as e:
                        err_msg = f"Genie request failed: {e}"
                        st.session_state["chat_history"].append({"role": "assistant", "texts": [err_msg]})
        st.rerun()

# ---- Franchise Board
with tab_fr:
    if df_fr.empty:
        st.info("No franchise data available.")
    else:
        st.subheader("Remaining purse by franchise")
        chart_df = df_fr.assign(selected=df_fr["team_code"] == team)
        bars = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("team_code:N", sort="-y", title=None),
                y=alt.Y("remaining_purse_cr:Q", title="Remaining purse (₹ Cr)"),
                color=alt.condition(alt.datum.selected, alt.value("#f2a900"), alt.value("#1f4fa8")),
                tooltip=[
                    alt.Tooltip("team_name:N", title="Team"),
                    alt.Tooltip("remaining_purse_cr:Q", title="Purse (₹ Cr)", format=".2f"),
                    alt.Tooltip("open_slots:Q", title="Open slots"),
                    alt.Tooltip("open_overseas_slots:Q", title="Overseas slots"),
                ],
            )
        )
        labels = bars.mark_text(dy=-8, color="#0b1f4b").encode(text=alt.Text("remaining_purse_cr:Q", format=".2f"))
        st.altair_chart((bars + labels).properties(height=340), width="stretch")
        st.caption(f"Selected franchise ({team}) is highlighted in gold.")

        st.subheader("Squad constraints")
        st.dataframe(
            df_fr,
            width="stretch",
            hide_index=True,
            column_config={
                "team_code": "Code",
                "team_name": "Team",
                "retained_count": st.column_config.NumberColumn("Retained"),
                "retained_overseas": st.column_config.NumberColumn("Retained overseas"),
                "total_spent_cr": st.column_config.NumberColumn("Spent (₹ Cr)", format="%.2f"),
                "remaining_purse_cr": st.column_config.ProgressColumn(
                    "Remaining purse (₹ Cr)", format="%.2f", min_value=0,
                    max_value=float(df_fr["remaining_purse_cr"].max()),
                ),
                "open_slots": st.column_config.NumberColumn("Open slots"),
                "open_overseas_slots": st.column_config.NumberColumn("Overseas slots"),
                "primary_auction_need": "Primary need",
            },
        )
        download(df_fr, "franchises_2027.csv", key="dl_fr")

# ---- Player Scout
with tab_scout:
    st.caption("Only players with `is_auction_eligible = TRUE` (auction_status = AVAILABLE) are shown.")
    mode = st.radio("View", ["Phase leaderboard", "Eligible player list"], horizontal=True)

    if mode == "Phase leaderboard":
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1.3, 1.6, 1])
        skill = c1.selectbox("Skill", ["Bowling", "Batting"])
        phase = c2.selectbox("Phase", ["Death", "Powerplay", "Middle", "All"])
        pitch = c3.selectbox("Pitch", ["All", "Batting Paradise", "Balanced / Seam", "Spin-Friendly"])
        seasons = c4.slider("Seasons", 2008, 2026, (2022, 2026))
        min_balls = c5.number_input("Min legal balls", min_value=0, max_value=2000, value=60, step=10)
        params = {"phase": phase, "pitch": pitch, "season_from": int(seasons[0]),
                  "season_to": int(seasons[1]), "min_balls": int(min_balls)}
        overseas_only = st.toggle("Overseas players only", value=False)

        with st.spinner("Loading leaderboard..."):
            lb = safe_query(BOWL_SQL if skill == "Bowling" else BAT_SQL, params)
        if overseas_only and not lb.empty:
            lb = lb[lb["is_overseas"].fillna(False).astype(bool)]

        if lb.empty:
            st.info("No eligible players match these filters. Try more seasons or a lower minimum.")
        else:
            metric, order = ("economy", "ascending") if skill == "Bowling" else ("strike_rate", "descending")
            st.markdown(f"**Top {len(lb)} eligible {skill.lower()} options** · ranked by `{metric}` ({order})")
            chart = (
                alt.Chart(lb.head(15))
                .mark_bar(color="#1f4fa8", cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("player_name:N", sort=alt.EncodingSortField(metric, order=order), title=None),
                    x=alt.X(f"{metric}:Q", title=metric.replace("_", " ").title()),
                    tooltip=list(lb.columns),
                )
                .properties(height=30 * min(len(lb), 15) + 30)
            )
            st.altair_chart(chart, width="stretch")
            st.dataframe(
                lb, width="stretch", hide_index=True,
                column_config={
                    "player_name": "Player", "is_overseas": st.column_config.CheckboxColumn("Overseas"),
                    "economy": st.column_config.NumberColumn("Economy", format="%.2f"),
                    "bowling_sr": st.column_config.NumberColumn("Bowling SR", format="%.1f"),
                    "strike_rate": st.column_config.NumberColumn("Strike rate", format="%.1f"),
                    "boundary_pct": st.column_config.NumberColumn("Boundary %", format="%.1f"),
                },
            )
            download(lb, f"eligible_{skill.lower()}_{phase.lower()}.csv", key="dl_lb")
    else:
        if df_pool.empty:
            st.info("No eligible player data available.")
        else:
            f1, f2, f3, f4 = st.columns([1.6, 1.2, 1, 1])
            search = f1.text_input("Search player", placeholder="e.g. Boult")
            roles = f2.multiselect("Role", sorted(df_pool["role"].dropna().unique()))
            overseas = f3.selectbox("Origin", ["All", "Overseas", "Indian"])
            new_face = f4.selectbox("Experience", ["All", "IPL experience", "New faces"])

            view = df_pool.copy()
            if search:
                view = view[view["player_name"].str.contains(search, case=False, na=False, regex=False)]
            if roles:
                view = view[view["role"].isin(roles)]
            if overseas != "All":
                view = view[view["is_overseas"] == (overseas == "Overseas")]
            if new_face != "All":
                view = view[view["is_new_face"] == (new_face == "New faces")]

            st.markdown(f"**{len(view)} of {len(df_pool)} auction-eligible players**")
            st.dataframe(
                view, width="stretch", hide_index=True, height=480,
                column_config={
                    "player_name": "Player", "role": "Role", "country": "Country",
                    "is_overseas": st.column_config.CheckboxColumn("Overseas"),
                    "is_new_face": st.column_config.CheckboxColumn("New face"),
                    "ipl_2026_team": "2026 team",
                    "last_ipl_season": st.column_config.NumberColumn("Last season", format="%d"),
                    "career_balls_faced": st.column_config.NumberColumn("Balls faced"),
                    "career_runs": st.column_config.NumberColumn("Runs"),
                    "career_bat_strike_rate": st.column_config.NumberColumn("Bat SR", format="%.1f"),
                    "career_balls_bowled": st.column_config.NumberColumn("Balls bowled"),
                    "career_wickets": st.column_config.NumberColumn("Wickets"),
                    "career_economy": st.column_config.NumberColumn("Economy", format="%.2f"),
                },
            )
            download(view, "eligible_players_2027.csv", key="dl_pool")

# ---- Locked Players
with tab_locked:
    df_av = safe_query(AVAILABILITY_SQL)
    if df_av.empty:
        st.info("No availability data available.")
    else:
        counts = df_av["auction_status"].value_counts()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Retained", int(counts.get("RETAINED", 0)))
        m2.metric("Traded", int(counts.get("TRADED", 0)))
        m3.metric("Retired", int(counts.get("RETIRED", 0)))
        m4.metric("Available", int(counts.get("AVAILABLE", 0)))

        q = st.text_input("Look up a player", placeholder="e.g. Bumrah, Kohli, Dhoni")
        if q:
            hits = df_av[
                df_av["full_name"].str.contains(q, case=False, na=False, regex=False)
                | df_av["cricsheet_name"].str.contains(q, case=False, na=False, regex=False)
            ]
            if hits.empty:
                st.warning(f"No player matching “{q}” in `dim_player_availability_2027`. Status unknown.")
            for _, h in hits.head(10).iterrows():
                verdict = "Eligible for the auction" if h["is_auction_eligible"] else "Not in the auction"
                st.markdown(
                    f'<div class="team-card"><h4>{h["full_name"]} '
                    f'<span class="badge badge-{h["auction_status"]}">{h["auction_status"]}</span></h4>'
                    f'<div class="row"><span>2027 team</span><b>{h["current_2027_team"] or "–"}</b></div>'
                    f'<div class="row"><span>Verdict</span><b>{verdict}</b></div>'
                    f'<div class="need">{h["status_note"] or ""}</div></div>',
                    unsafe_allow_html=True,
                )

        st.subheader("All locked players")
        locked = df_av[~df_av["is_auction_eligible"].fillna(False).astype(bool)]
        s1, s2 = st.columns(2)
        status_f = s1.multiselect("Status", ["RETAINED", "TRADED", "RETIRED"], default=["RETAINED", "TRADED", "RETIRED"])
        team_f = s2.multiselect("2027 team", sorted(locked["current_2027_team"].dropna().unique()))
        locked = locked[locked["auction_status"].isin(status_f)]
        if team_f:
            locked = locked[locked["current_2027_team"].isin(team_f)]
        st.dataframe(
            locked.drop(columns=["is_auction_eligible"]), width="stretch", hide_index=True, height=420,
            column_config={
                "full_name": "Player", "cricsheet_name": "Cricsheet name", "current_2027_team": "2027 team",
                "is_overseas": st.column_config.CheckboxColumn("Overseas"), "auction_status": "Status",
                "status_note": "Note",
            },
        )
        download(locked, "locked_players_2027.csv", key="dl_locked")

st.caption(f"Data: `{CS}` Gold tables · refreshed daily at 06:00 IST by the IPL2027 End-to-End Pipeline job.")