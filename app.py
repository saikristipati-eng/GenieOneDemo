import os
import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from databricks import sql

# Initialize Databricks SDK & Config (automatically uses App Service Principal in production)
cfg = Config()
w = WorkspaceClient()

GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID", "01f1e8bb7e111fc1aecebf304c663fed")
SQL_WAREHOUSE_ID = os.getenv("SQL_WAREHOUSE_ID")

st.set_page_config(
    page_title="IPL 2027 Auction & Matchup Intelligence",
    page_icon="🏏",
    layout="wide"
)

st.title("🏏 IPL 2027 Auction & Matchup Intelligence")
st.caption("Gold Star Schema (`ipl2027.main`) + Databricks Genie Agent (`01f1e8bb7e111fc1aecebf304c663fed`)")

# --- Helper: Query Gold Tables via SQL Warehouse ---
@st.cache_data(ttl=30)
def query_gold(sql_text: str) -> pd.DataFrame:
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
            cur.execute(sql_text)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
    return pd.DataFrame(rows, columns=cols)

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

    texts, queries, tables = [], [], []
    for att in (msg.attachments or []):
        if att.text and att.text.content:
            texts.append(att.text.content)
        if att.query and att.query.query:
            queries.append(att.query.query)
            if SQL_WAREHOUSE_ID:
                try:
                    df_out = query_gold(att.query.query)
                    if not df_out.empty:
                        tables.append(df_out)
                except Exception as exc:
                    texts.append(f"_SQL preview note: {exc}_")
    return {"texts": texts, "queries": queries, "tables": tables}

# --- Top KPI Banner ---
df_franchises = query_gold("""
    SELECT team_code, team_name, remaining_purse_cr, open_slots, open_overseas_slots, primary_auction_need
    FROM ipl2027.main.dim_franchises_2027
    ORDER BY remaining_purse_cr DESC
""")

if not df_franchises.empty:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Auction Purse", f"₹{df_franchises['remaining_purse_cr'].sum():.2f} Cr")
    k2.metric("Total Open Slots", int(df_franchises["open_slots"].sum()))
    k3.metric("Open Overseas Slots", int(df_franchises["open_overseas_slots"].sum()))
    leader = df_franchises.iloc[0]
    k4.metric("Top Purse Team", f"{leader['team_code']} (₹{leader['remaining_purse_cr']:.2f} Cr)")

    with st.expander("📊 Franchise Purses & Roster Constraints (`dim_franchises_2027`)", expanded=False):
        st.dataframe(df_franchises, use_container_width=True)
else:
    st.info("Attach your SQL Warehouse (`sql-warehouse`) in the App Environment tab to display live KPI tables.")

st.divider()

# --- Main Layout: Quick Strategy Prompts (Left) & Genie Chat (Right) ---
left, right = st.columns([1, 2.2])

with left:
    st.subheader("⚡ Quick Scouting Prompts")
    team = st.selectbox(
        "Select Franchise",
        ["LSG", "KKR", "SRH", "DC", "MI", "CSK", "RR", "PBKS", "RCB", "GT"]
    )

    if st.button(f"📋 Best Auction Targets for {team}", use_container_width=True):
        st.session_state["queued_prompt"] = (
            f"Check {team}'s remaining purse, open slots, and open overseas slots. "
            f"Recommend the best available 2027 auction targets (excluding RETAINED, TRADED, OPTED_OUT, and RETIRED players) "
            f"that match {team}'s primary auction need with phase performance stats."
        )

    if st.button("🎯 Top Available Death Bowlers", use_container_width=True):
        st.session_state["queued_prompt"] = (
            "Rank the top 5 available 2027 auction bowlers by Death-over economy rate (minimum 60 legal balls), "
            "excluding any retained, traded, opted-out, or retired players."
        )

    if st.button("🔥 Best Flat-Pitch Finishers", use_container_width=True):
        st.session_state["queued_prompt"] = (
            "Which available 2027 auction batters have the highest Death-over strike rate on Batting Paradise pitches "
            "(minimum 60 legal balls faced)?"
        )

    if st.button("🔄 Reset Genie Chat", use_container_width=True):
        st.session_state["genie_conversation_id"] = None
        st.session_state["chat_history"] = []
        st.rerun()

with right:
    st.subheader("🤖 Ask Your IPL 2027 Genie Agent")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for item in st.session_state["chat_history"]:
        with st.chat_message(item["role"]):
            for t in item.get("texts", []):
                st.markdown(t)
            for df_t in item.get("tables", []):
                st.dataframe(df_t, use_container_width=True)
            for q in item.get("queries", []):
                with st.expander("🔍 Auditable SQL Generated by Genie"):
                    st.code(q, language="sql")

    user_input = st.chat_input("Ask about player phase stats, availability status, or franchise purses...")
    prompt_to_run = user_input or st.session_state.pop("queued_prompt", None)

    if prompt_to_run:
        st.session_state["chat_history"].append({"role": "user", "texts": [prompt_to_run]})
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            with st.spinner("Genie Agent analyzing Gold tables..."):
                try:
                    result = send_to_genie(prompt_to_run)
                    for t in result["texts"]:
                        st.markdown(t)
                    for df_t in result["tables"]:
                        st.dataframe(df_t, use_container_width=True)
                    for q in result["queries"]:
                        with st.expander("🔍 Auditable SQL Generated by Genie"):
                            st.code(q, language="sql")
                    st.session_state["chat_history"].append({"role": "assistant", **result})
                except Exception as e:
                    err_msg = f"Error querying Genie Space `{GENIE_SPACE_ID}`: {e}"
                    st.error(err_msg)
                    st.session_state["chat_history"].append({"role": "assistant", "texts": [err_msg]})