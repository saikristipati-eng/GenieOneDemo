# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,IPL 2027 End-to-End Pipeline
# MAGIC %md
# MAGIC # IPL 2027 End-to-End Pipeline (Bronze -> Silver -> Gold)
# MAGIC
# MAGIC One notebook that loads **both** sources into a single Bronze layer – the 5 Cricsheet CSV files from the Unity Catalog volume **and** the CricketData.org API (series, squads, player profiles) – then builds Silver, the Gold star schema, the Genie views, and data quality tests. Run it top to bottom with **Run all**.
# MAGIC
# MAGIC ```
# MAGIC   Volume CSVs (5 files)        CricketData.org API (series, squads, players_info)
# MAGIC           \                         /
# MAGIC            v                       v
# MAGIC    BRONZE  raw copies + _ingested_at / _source_file   (bronze_*, bronze_api_*)
# MAGIC            |
# MAGIC            v
# MAGIC    SILVER  cleaned, team codes, cricket rules, API -> Cricsheet name matching
# MAGIC            |
# MAGIC            v
# MAGIC    GOLD    fact_ball_by_ball + dims, career summary, 2027 player pool,
# MAGIC            new faces, phase / matchup views, PK/FK + comments
# MAGIC            |
# MAGIC            v
# MAGIC    TESTS   assertions - the run fails loudly if anything does not reconcile
# MAGIC ```
# MAGIC
# MAGIC **Before the first run (one time):** store your CricketData.org key as a secret – `databricks secrets create-scope cricketdata` then `databricks secrets put-secret cricketdata api_key`.
# MAGIC
# MAGIC **API hit budget (free plan = 100/day):** a live run costs about 2 hits (series + squads) plus 1 hit per *new* new-face profile (cached profiles are never re-fetched). Set the `api_mode` widget to `cached` to rebuild everything from the raw JSON already saved in the volume – **0 hits**.

# COMMAND ----------

# DBTITLE 1,Step 0 - Setup
# MAGIC %md
# MAGIC ## Step 0 – Setup
# MAGIC Config, the `api_mode` widget and small helpers used everywhere:
# MAGIC * `read_csv` – reads a CSV from the volume with a header and inferred types
# MAGIC * `save` – overwrites a Delta table and prints its row count so you can eyeball every step
# MAGIC * `call_api` – calls one CricketData.org endpoint, saves the raw JSON in the volume (our receipt), and prints the daily hit count. In `cached` mode it reads the latest saved JSON instead and spends **no hits**.
# MAGIC
# MAGIC The API key is read with `dbutils.secrets.get`, so it never appears in code or output, and error messages never include the request URL (which contains the key).

# COMMAND ----------

# DBTITLE 1,Config, widget and helpers
# ==============================================================================
# CELL 1: STEP 0 - ENVIRONMENT SETUP, WIDGETS & REUSABLE HELPER FUNCTIONS
# ==============================================================================
import datetime
import json
import pathlib
import requests
from pyspark.sql import functions as F

# Unity Catalog 3-level namespace: <catalog>.<schema>.<table>
CATALOG = "ipl2027"
SCHEMA = "main"
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/main"
spark.sql(f"USE {CATALOG}.{SCHEMA}")

# Databricks Widget: Allows toggling between live API calls and 0-hit cached JSON
dbutils.widgets.dropdown("api_mode", "cached", ["live", "cached"], "API mode")
API_MODE = dbutils.widgets.get("api_mode")

# Dictionary mapping target Bronze Delta tables -> source CSV filenames in the Volume
# Includes the 5 historical Cricsheet files + 2 official BCCI Nov 18, 2026 retention CSVs
CSV_FILES = {
    "bronze_ball_by_ball":        "ball_by_ball_data.csv",
    "bronze_matches":             "ipl_matches_data.csv",
    "bronze_players":             "players-data-updated.csv",
    "bronze_team_aliases":        "team_aliases.csv",
    "bronze_teams":               "teams_data.csv",
    "bronze_franchises_2027":     "ipl2027_franchises.csv",
    "bronze_player_availability": "ipl2027_player_availability.csv",
}

# CricketData.org API configuration & local Volume landing directory for raw JSON receipts
API_BASE = "https://api.cricapi.com/v1"
SECRET_SCOPE, SECRET_KEY = "cricketdata", "api_key"
LANDING = pathlib.Path(f"{VOLUME_PATH}/api_landing/cricketdata")
LANDING.mkdir(parents=True, exist_ok=True)

# Retrieve API key securely via Databricks Secrets (never hardcoded in source code)
API_KEY = None
if API_MODE == "live":
    try:
        API_KEY = dbutils.secrets.get(SECRET_SCOPE, SECRET_KEY)
    except Exception as e:
        raise RuntimeError(
            f"Secret {SECRET_SCOPE}/{SECRET_KEY} not found - create it first, "
            "or switch the api_mode widget to 'cached'."
        ) from e


def read_csv(file_name: str):
    """
    Reads a CSV from Unity Catalog Volume using server-side schema inference (DESCRIBE QUERY).
    Guards against Spark inferring 'T20' strings as TIME types by casting any time* column to STRING.
    """
    path = f"{VOLUME_PATH}/{file_name}"
    cols = spark.sql(
        f"DESCRIBE QUERY SELECT * FROM read_files('{path}', format => 'csv', header => true, inferSchema => true)"
    ).collect()
    ddl = ", ".join(
        f"`{r.col_name}` {'string' if r.data_type.startswith('time') else r.data_type}"
        for r in cols if r.col_name != "_rescued_data"
    )
    return spark.read.option("header", True).schema(ddl).csv(path)


def save(df, table_name: str):
    """
    Materializes a Spark DataFrame as a managed Delta table in Unity Catalog.
    Uses overwrite + overwriteSchema to safely evolve columns across pipeline updates.
    """
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table_name)
    print(f"{table_name:<30} {spark.table(table_name).count():>8,} rows")


def clean_column_name(name: str) -> str:
    """Normalizes CSV headers to snake_case so downstream SQL queries never need backticks."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def to_int(value):
    """Safely casts nullable API strings to Python int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _tag(params: dict) -> str:
    """Creates a filesystem-safe cache key from API query parameters."""
    return "_".join(str(v) for v in params.values()).replace(" ", "-")[:60]


def call_api(endpoint: str, **params) -> dict:
    """
    Fetches data from CricketData.org with built-in JSON caching in the Volume.
    In 'cached' mode, reads the latest saved JSON receipt to consume 0 API hits.
    """
    tag = _tag(params)
    if API_MODE == "cached":
        files = sorted(LANDING.glob(f"{endpoint}_{tag}_*.json"))
        if not files:
            raise FileNotFoundError(f"No cached JSON for {endpoint} ({tag}) - run once with api_mode=live")
        print(f"{endpoint}: using cached {files[-1].name}")
        return json.loads(files[-1].read_text())

    resp = requests.get(f"{API_BASE}/{endpoint}", params={"apikey": API_KEY, **params}, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"{endpoint}: HTTP {resp.status_code}")  # Avoids logging URL/API key
    body = resp.json()
    if body.get("status") != "success":
        raise RuntimeError(f"{endpoint} failed: {body.get('reason') or body.get('status')}")

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
    (LANDING / f"{endpoint}_{tag}_{stamp}.json").write_text(json.dumps(body))
    info = body.get("info") or {}
    print(f"{endpoint}: hits today {info.get('hitsToday')}/{info.get('hitsLimit')}")
    return body


print(f"Environment ready: {CATALOG}.{SCHEMA} | api_mode = {API_MODE}")

# COMMAND ----------

# DBTITLE 1,Step 1 - Bronze layer
# MAGIC %md
# MAGIC ## Step 1 – Bronze layer (raw data from BOTH sources)
# MAGIC **Goal:** land every source as-is in Delta so we always have a copy of the raw data.
# MAGIC
# MAGIC | Bronze table | Source |
# MAGIC | --- | --- |
# MAGIC | `bronze_ball_by_ball`, `bronze_matches`, `bronze_players`, `bronze_team_aliases`, `bronze_teams` | Cricsheet CSV files in the volume |
# MAGIC | `bronze_api_series` | API `series` – every IPL season and its `series_id` (1 hit) |
# MAGIC | `bronze_api_squads` | API `series_squad` – latest IPL season squads, one row per player per team (1 hit) |
# MAGIC | `bronze_api_player_info`, `bronze_api_player_stats` | API `players_info` – profiles of new faces (Step 3, needs the name matching first) |
# MAGIC
# MAGIC Only two things happen here: column names are tidied and audit columns (`_ingested_at`, `_source_file`) are added. **No filtering, joins or business rules** – that's Silver's job.

# COMMAND ----------

# DBTITLE 1,Bronze 1a - CSV files
# ==============================================================================
# CELL 2: STEP 1A - BRONZE INGESTION FOR VOLUME CSV FILES
# ==============================================================================
# Principle: Bronze stores raw, unfiltered data with audit lineage columns
# (_ingested_at timestamp and _source_file name) for full data traceability.

for table_name, file_name in CSV_FILES.items():
    df = read_csv(file_name)
    df = df.toDF(*[clean_column_name(c) for c in df.columns])
    df = (
        df.withColumn("_ingested_at", F.current_timestamp())
          .withColumn("_source_file", F.lit(file_name))
    )
    save(df, table_name)

# COMMAND ----------

# DBTITLE 1,Bronze 1b - API series
# ==============================================================================
# CELL 3: STEP 1B - BRONZE INGESTION FOR IPL SERIES LIST (API)
# ==============================================================================
# Queries the 'series' endpoint to discover the latest IPL season's unique series_id.

body = call_api("series", offset=0, search="Indian Premier League")

series_rows = [
    (
        s.get("id"), s.get("name"), s.get("startDate"), s.get("endDate"),
        to_int(s.get("t20")), to_int(s.get("squads")), to_int(s.get("matches")),
    )
    for s in body.get("data") or []
]
series_schema = (
    "series_id string, series_name string, start_date string, end_date string, "
    "t20_matches int, squads int, matches int"
)

save(
    spark.createDataFrame(series_rows, series_schema)
    .withColumn("_ingested_at", F.current_timestamp())
    .withColumn("_source_file", F.lit("api:series")),
    "bronze_api_series",
)

# COMMAND ----------

# DBTITLE 1,Bronze 1c - API squads
# ==============================================================================
# CELL 4: STEP 1C - BRONZE INGESTION FOR LATEST IPL SQUADS (API)
# ==============================================================================
# Extracts the 4-digit year from series_name to reliably pick the newest IPL squad list.

latest = (
    spark.table("bronze_api_series")
    .filter(F.col("series_name").rlike("(?i)indian premier league") & (F.col("squads") > 0))
    .withColumn("season_year", F.regexp_extract("series_name", r"(20\d{2})", 1).cast("int"))
    .orderBy(F.col("season_year").desc())
    .first()
)
if latest is None:
    raise RuntimeError("No IPL series with squads found in bronze_api_series.")

SERIES_IDS = [latest.series_id]
print(f"Pulling squads for: {latest.series_name} ({latest.series_id})")

squad_rows = []
for series_id in SERIES_IDS:
    body = call_api("series_squad", id=series_id)
    for team in body.get("data") or []:
        for p in team.get("players") or []:
            squad_rows.append((
                series_id, team.get("teamName"), team.get("shortname"),
                p.get("id"), p.get("name"), p.get("role"),
                p.get("battingStyle"), p.get("bowlingStyle"), p.get("country"),
            ))

squad_schema = (
    "series_id string, team_name string, team_short string, player_id string, player_name string, "
    "role string, batting_style string, bowling_style string, country string"
)

save(
    spark.createDataFrame(squad_rows, squad_schema)
    .withColumn("_ingested_at", F.current_timestamp())
    .withColumn("_source_file", F.lit("api:series_squad")),
    "bronze_api_squads",
)

# COMMAND ----------

# DBTITLE 1,Step 2 - Silver layer
# MAGIC %md
# MAGIC ## Step 2 – Silver layer (cleaned & conformed)
# MAGIC
# MAGIC **2a. Teams** – in the CSVs teams are numeric IDs (`team1`, `team_batting`, ...). IDs stay the same across renames (Delhi Daredevils and Delhi Capitals are both 252), so each ID is mapped to the short code used by `dim_franchises_2027` (`DC`, `PBKS`, `RCB`, ...).
# MAGIC
# MAGIC **2b. Matches** – one row per `match_id`; `venue_clean` drops the city suffix; `pitch_type` is a simple venue classification (Batting Paradise / Spin-Friendly / Balanced / Seam).
# MAGIC
# MAGIC **2c. Players** – de-duplicated on `player_id`. `player_name` is the Cricsheet short name (e.g. `M Pathirana`) used in ball-by-ball.
# MAGIC
# MAGIC **2d. Ball-by-ball** – cricket rules applied once so every downstream query uses the same logic:
# MAGIC
# MAGIC | Column | Rule |
# MAGIC | --- | --- |
# MAGIC | filter | innings 1 and 2 only, no super overs |
# MAGIC | `over_num` | raw overs start at 0, so +1 -> overs 1..20 |
# MAGIC | `match_phase` | Powerplay = 1-6, Middle = 7-15, Death = 16-20 |
# MAGIC | `is_legal_ball` | 1 unless wide or no-ball (denominator for strike rate and economy) |
# MAGIC | `is_bowler_wicket` | 1 only for bowled, caught, lbw, stumped, caught and bowled, hit wicket (run outs do not count) |
# MAGIC | `bowler_runs_conceded` | batter runs + wides + no-balls (byes / leg-byes are not charged to the bowler) |
# MAGIC
# MAGIC **2e. API players -> Cricsheet names** – the API says "Virat Kohli", Cricsheet says "V Kohli". Three passes: `manual_fix` (hand-checked pairs) -> `exact_name` -> `surname_initial` (with guards so "Amit Kumar" can't match "Ashwani Kumar"). Anything left is `unmatched` = a new face with no IPL deliveries.

# COMMAND ----------

# DBTITLE 1,Silver 2a - Teams and aliases
# ==============================================================================
# CELL 5: STEP 2A - SILVER TEAMS & FRANCHISE CODE CONFORMANCE
# ==============================================================================
# Maps numeric Cricsheet team_ids (which persist across franchise renames like
# Delhi Daredevils -> Delhi Capitals) to standardized 3/4-letter team_codes.

TEAM_CODES = {
    1: "RCB", 2: "SRH", 3: "MI", 4: "RPS", 5: "GL", 6: "KKR",
    129: "CSK", 134: "RR", 252: "DC", 494: "PBKS", 614: "LSG", 615: "GT",
    1068: "DCH", 1414: "KTK", 1419: "PWI", 3604: "RPS",
}
team_codes = spark.createDataFrame(list(TEAM_CODES.items()), "team_id int, team_code string")

save(
    spark.table("bronze_teams")
    .select(F.col("team_id").cast("int").alias("team_id"), F.trim("team_name").alias("team_name"))
    .dropDuplicates(["team_id"])
    .join(team_codes, "team_id", "left"),
    "silver_teams",
)

save(
    spark.table("bronze_team_aliases")
    .select(F.trim("alias_name").alias("alias_name"), F.col("team_id").cast("int").alias("team_id"))
    .dropDuplicates(["alias_name"])
    .join(team_codes, "team_id", "left"),
    "silver_team_aliases",
)

# COMMAND ----------

# DBTITLE 1,Silver 2b - Matches
# ==============================================================================
# CELL 6: STEP 2B - SILVER MATCHES & PITCH ARCHETYPE CLASSIFICATION
# ==============================================================================
# Strips city suffixes from venue strings and buckets stadiums into 3 T20 pitch types
# so analysts can evaluate player performance by venue behavior.

BATTING_PARADISE = ["Chinnaswamy", "Wankhede", "Eden Gardens", "Rajiv Gandhi", "Arun Jaitley", "Feroz Shah Kotla"]
SPIN_FRIENDLY    = ["Chidambaram", "Ekana", "Sawai Mansingh", "Narendra Modi", "Sardar Patel"]

team_lookup = spark.table("silver_teams").select("team_id", "team_code")


def team_code_for(id_col: str, code_col: str):
    """Creates a lightweight lookup DataFrame for joining team codes onto match/delivery IDs."""
    return team_lookup.select(F.col("team_id").alias(id_col), F.col("team_code").alias(code_col))


save(
    spark.table("bronze_matches")
    .dropDuplicates(["match_id"])
    .withColumn("venue_clean", F.trim(F.split("venue", ",").getItem(0)))
    .withColumn(
        "pitch_type",
        F.when(F.col("venue_clean").rlike("|".join(BATTING_PARADISE)), "Batting Paradise")
         .when(F.col("venue_clean").rlike("|".join(SPIN_FRIENDLY)), "Spin-Friendly")
         .otherwise("Balanced / Seam"),
    )
    .join(team_code_for("team1", "team1_code"), "team1", "left")
    .join(team_code_for("team2", "team2_code"), "team2", "left")
    .drop("_ingested_at", "_source_file"),
    "silver_matches",
)

# COMMAND ----------

# DBTITLE 1,Silver 2c - Players
# ==============================================================================
# CELL 7: STEP 2C - SILVER PLAYER DIMENSION CLEANSING
# ==============================================================================
# Deduplicates on player_id and trims whitespace on short/full player names.

save(
    spark.table("bronze_players")
    .dropDuplicates(["player_id"])
    .withColumn("player_name", F.trim("player_name"))
    .withColumn("player_full_name", F.trim("player_full_name"))
    .drop("_ingested_at", "_source_file"),
    "silver_players",
)

# COMMAND ----------

# DBTITLE 1,Silver 2d - Ball by ball
# ==============================================================================
# CELL 8: STEP 2D - SILVER BALL-BY-BALL & CRICKET DOMAIN RULES
# ==============================================================================
# Centralizes official T20 scoring rules once in Silver so every downstream Gold
# table and Genie query uses identical denominators and wicket definitions:
#   - Excludes Super Overs (innings 1 & 2 only)
#   - Match Phases: Powerplay (1-6), Middle (7-15), Death (16-20)
#   - Legal Balls: Excludes wides and no-balls (strike rate / economy denominator)
#   - Bowler Wickets: Excludes run-outs, retired hurt, and obstructing the field
#   - Bowler Runs Conceded: Batter runs + wides + no-balls (excludes byes/leg-byes)

BOWLER_WICKETS = ["bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"]


def is_true(col_name: str):
    """Safely coerces nullable boolean columns to False so ~ (NOT) never drops NULL rows."""
    return F.coalesce(F.col(col_name), F.lit(False))


def as_int(col_name: str):
    """Safely casts nullable numeric columns to integer with 0 fallback."""
    return F.coalesce(F.col(col_name).cast("int"), F.lit(0))


balls = spark.table("bronze_ball_by_ball")
over_offset = 1 if balls.agg(F.min("over_number")).first()[0] == 0 else 0

save(
    balls
    .filter(F.col("innings").isin(1, 2) & ~is_true("is_super_over"))
    .withColumn("over_num", F.col("over_number").cast("int") + over_offset)
    .withColumn(
        "match_phase",
        F.when(F.col("over_num") <= 6, "Powerplay")
         .when(F.col("over_num") <= 15, "Middle")
         .otherwise("Death"),
    )
    .withColumn("is_legal_ball", F.when(~is_true("is_wide_ball") & ~is_true("is_no_ball"), 1).otherwise(0))
    .withColumn(
        "is_bowler_wicket",
        F.when(is_true("is_wicket") & F.lower(F.trim("wicket_kind")).isin(BOWLER_WICKETS), 1).otherwise(0),
    )
    .withColumn("bowler_runs_conceded", as_int("batter_runs") + as_int("wide_ball_runs") + as_int("no_ball_runs"))
    .join(team_code_for("team_batting", "batting_team_code"), "team_batting", "left")
    .join(team_code_for("team_bowling", "bowling_team_code"), "team_bowling", "left")
    .select(
        "season_id", "match_id", "innings", "over_num", "ball_number", "match_phase",
        "batting_team_code", "bowling_team_code",
        F.trim("batter").alias("batter_name"),
        F.trim("bowler").alias("bowler_name"),
        F.trim("batsman_type").alias("batter_hand"),
        F.trim("bowler_type").alias("bowler_style"),
        as_int("batter_runs").alias("batter_runs"),
        as_int("extras").alias("extras"),
        as_int("total_runs").alias("total_runs"),
        "bowler_runs_conceded",
        "is_legal_ball",
        "is_bowler_wicket",
        F.trim("wicket_kind").alias("wicket_kind"),
        F.trim("player_out").alias("player_out"),
    ),
    "silver_ball_by_ball",
)

# COMMAND ----------

# DBTITLE 1,Silver 2e - Manual name fixes
# ==============================================================================
# CELL 9: STEP 2E (PART 1) - MANUAL ENTITY RESOLUTION OVERRIDES
# ==============================================================================
# Maps players whose API full names differ structurally from Cricsheet initials
# (e.g., "Varun Chakaravarthy" -> "CV Varun", "Vaibhav Sooryavanshi" -> "V Suryavanshi").
# Includes a left_anti validation guard to fail immediately if a typo is entered.

name_fixes = [
    ("Rohit Sharma",          "RG Sharma",           "many Sharmas share the R initial"),
    ("Rinku Singh",           "RK Singh",            "many Singhs share the R initial"),
    ("Varun Chakaravarthy",   "CV Varun",            "Cricsheet uses Varun as surname"),
    ("Sai Sudharsan",         "B Sai Sudharsan",     "two-word surname"),
    ("Prasidh Krishna",       "M Prasidh Krishna",   "two-word surname"),
    ("Wanindu Hasaranga",     "PWH de Silva",        "Cricsheet uses de Silva"),
    ("Cameron Green",         "C Green",             "two C Greens in Cricsheet"),
    ("Dasun Shanaka",         "MD Shanaka",          "first name starts with D, initials start with M"),
    ("Dushmantha Chameera",   "PVD Chameera",        "first name starts with D, initials start with P"),
    ("Nitish Kumar Reddy",    "Nithish Kumar Reddy", "spelling differs (Nitish / Nithish)"),
    ("Finn Allen",            "FH Allen",            "two F Allens in Cricsheet"),
    ("Vaibhav Sooryavanshi",  "V Suryavanshi",       "spelling differs (Sooryavanshi / Suryavanshi)"),
    ("Shahrukh Khan",         "M Shahrukh Khan",     "Cricsheet initial M (Masood)"),
    ("Lockie Ferguson",       "LH Ferguson",         "nickname: Lockie = Lachlan"),
    ("Dilshan Madushanka",    "D Madushanka",        "Cricsheet full name recorded as K Dasun Madusanka"),
]
fixes_df = spark.createDataFrame(name_fixes, "api_name string, cricsheet_name string, reason string")

# Validation Guard: Reject any mapping pointing to a non-existent Cricsheet player
bad = fixes_df.join(
    spark.table("silver_players"),
    fixes_df.cricsheet_name == F.col("player_name"),
    "left_anti"
).collect()
if bad:
    raise ValueError(f"Unknown Cricsheet names in name_fixes: {[r.cricsheet_name for r in bad]}")

save(fixes_df, "silver_api_name_fixes")

# COMMAND ----------

# DBTITLE 1,Silver 2e - Match API players
# ==============================================================================
# CELL 10: STEP 2E (PART 2) - 3-PASS ENTITY RESOLUTION ENGINE
# ==============================================================================
# Links live API squad players to historical Cricsheet delivery names using:
#   Pass 0: manual_fix      (hand-verified pairs from silver_api_name_fixes)
#   Pass 1: exact_name      (case-insensitive match on full or short name)
#   Pass 2: surname_initial (1-to-1 unique surname + first initial match with regex guards)
# Remaining 'unmatched' players are flagged as uncapped/new IPL faces.

spark.sql("""
CREATE OR REPLACE TABLE silver_api_players AS
WITH api AS (
    SELECT DISTINCT
        player_id                                            AS api_player_id,
        TRIM(player_name)                                    AS api_name,
        role                                                 AS api_role,
        batting_style, bowling_style, country, team_name, series_id,
        LOWER(element_at(split(TRIM(player_name), ' '), -1)) AS surname,
        LOWER(substr(TRIM(player_name), 1, 1))               AS first_initial,
        LOWER(split(TRIM(player_name), ' ')[0])              AS first_name
    FROM bronze_api_squads
    WHERE player_id IS NOT NULL
),
dim AS (
    SELECT
        player_name                                    AS cricsheet_name,
        player_full_name,
        LOWER(element_at(split(player_name, ' '), -1)) AS surname,
        LOWER(substr(player_name, 1, 1))               AS first_initial,
        split(player_name, ' ')[0]                     AS first_token
    FROM silver_players
),
manual AS (
    SELECT a.api_player_id, MIN(f.cricsheet_name) AS cricsheet_name, 'manual_fix' AS match_method
    FROM api a
    JOIN silver_api_name_fixes f ON LOWER(a.api_name) = LOWER(f.api_name)
    GROUP BY a.api_player_id
),
exact AS (
    SELECT a.api_player_id, MIN(d.cricsheet_name) AS cricsheet_name, 'exact_name' AS match_method
    FROM api a
    JOIN dim d ON LOWER(a.api_name) IN (LOWER(d.player_full_name), LOWER(d.cricsheet_name))
    WHERE a.api_player_id NOT IN (SELECT api_player_id FROM manual)
    GROUP BY a.api_player_id
),
fuzzy AS (
    SELECT a.api_player_id, MIN(d.cricsheet_name) AS cricsheet_name, 'surname_initial' AS match_method
    FROM api a
    JOIN dim d
      ON a.surname = d.surname AND a.first_initial = d.first_initial
     AND (d.first_token RLIKE '^[A-Z]{1,4}$' OR LOWER(d.first_token) = a.first_name)
     AND (d.player_full_name IS NULL OR LOWER(d.player_full_name) RLIKE concat('(^| )', a.first_name))
    WHERE a.api_player_id NOT IN (SELECT api_player_id FROM exact)
      AND a.api_player_id NOT IN (SELECT api_player_id FROM manual)
      AND d.cricsheet_name NOT IN (SELECT cricsheet_name FROM manual UNION SELECT cricsheet_name FROM exact)
    GROUP BY a.api_player_id
    HAVING COUNT(DISTINCT d.cricsheet_name) = 1
),
fuzzy_unique AS (
    SELECT * FROM fuzzy
    WHERE cricsheet_name IN (SELECT cricsheet_name FROM fuzzy GROUP BY cricsheet_name HAVING COUNT(*) = 1)
),
matched AS (
    SELECT * FROM manual
    UNION ALL SELECT * FROM exact
    UNION ALL SELECT * FROM fuzzy_unique
)
SELECT
    a.api_player_id, a.api_name, a.api_role, a.batting_style, a.bowling_style,
    a.country, a.team_name, a.series_id,
    m.cricsheet_name,
    COALESCE(m.match_method, 'unmatched') AS match_method
FROM api a
LEFT JOIN matched m USING (api_player_id)
""")

# Cardinality Guard: Ensures 1-to-1 integrity (no Cricsheet player mapped twice)
dupes = spark.sql("""
    SELECT cricsheet_name FROM silver_api_players
    WHERE cricsheet_name IS NOT NULL
    GROUP BY cricsheet_name HAVING COUNT(*) > 1
""").collect()
assert not dupes, f"Duplicate Cricsheet mappings detected: {[r.cricsheet_name for r in dupes]}"

# COMMAND ----------

# DBTITLE 1,Step 3 - Bronze top-up: new-face profiles
# MAGIC %md
# MAGIC ## Step 3 – Bronze top-up: API profiles for new faces
# MAGIC This is still **Bronze** (raw API data), but it has to run after Step 2e: we only know who the new faces are once matching is done, and calling `players_info` for all ~258 squad players would blow the 100-hits/day budget.
# MAGIC
# MAGIC * Only `unmatched` players are fetched (1 hit each), and players already in `bronze_api_player_info` are **never re-fetched** – so a normal re-run costs 0 hits here.
# MAGIC * Rows are written only after every call succeeds, so a failed run never leaves half-loaded players.
# MAGIC * In `cached` mode profiles are read from saved JSON; any player with no saved JSON is skipped with a message.

# COMMAND ----------

# DBTITLE 1,Bronze 3 - Fetch new-face profiles
# ==============================================================================
# CELL 11: STEP 3 - INCREMENTAL PROFILE ENRICHMENT FOR UNMATCHED NEW FACES
# ==============================================================================
# Fetches bio & international caps (players_info) ONLY for 'unmatched' players
# not yet cached in bronze_api_player_info, preserving our 100-hits/day budget.

INFO_SCHEMA = ("player_id string, player_name string, date_of_birth string, role string, "
               "batting_style string, bowling_style string, place_of_birth string, country string")
STATS_SCHEMA = "player_id string, fn string, match_type string, stat string, value string"

for table, schema in [("bronze_api_player_info", INFO_SCHEMA), ("bronze_api_player_stats", STATS_SCHEMA)]:
    if not spark.catalog.tableExists(table):
        spark.sql(f"CREATE TABLE {table} ({schema}, _ingested_at timestamp)")

new_face_ids = [
    r.api_player_id
    for r in spark.sql("SELECT DISTINCT api_player_id FROM silver_api_players WHERE match_method = 'unmatched'").collect()
]
already = {r.player_id for r in spark.table("bronze_api_player_info").select("player_id").collect()}
to_fetch = [p for p in new_face_ids if p not in already]
print(f"{len(new_face_ids)} new faces | {len(set(new_face_ids) & already)} cached | {len(to_fetch)} to fetch")


def clean(value):
    value = (value or "").strip()
    return None if value in ("", "--") else value


info_rows, stat_rows = [], []
for player_id in to_fetch:
    try:
        d = call_api("players_info", id=player_id).get("data") or {}
    except FileNotFoundError as e:
        print(f"  skipped: {e}")
        continue
    info_rows.append((
        player_id, clean(d.get("name")), clean(d.get("dateOfBirth")), clean(d.get("role")),
        clean(d.get("battingStyle")), clean(d.get("bowlingStyle")),
        clean(d.get("placeOfBirth")), clean(d.get("country")),
    ))
    for s in d.get("stats") or []:
        stat_rows.append((player_id, clean(s.get("fn")), clean(s.get("matchtype")),
                          clean(s.get("stat")), clean(s.get("value"))))

if info_rows:
    (spark.createDataFrame(info_rows, INFO_SCHEMA).withColumn("_ingested_at", F.current_timestamp())
        .write.mode("append").saveAsTable("bronze_api_player_info"))
    if stat_rows:
        (spark.createDataFrame(stat_rows, STATS_SCHEMA).withColumn("_ingested_at", F.current_timestamp())
            .write.mode("append").saveAsTable("bronze_api_player_stats"))

# COMMAND ----------

# DBTITLE 1,Step 4 - Gold layer
# MAGIC %md
# MAGIC ## Step 4 – Gold layer (star schema for analytics and Genie)
# MAGIC
# MAGIC ```
# MAGIC                          dim_matches
# MAGIC                               |
# MAGIC   dim_players_enriched ---- fact_ball_by_ball ---- dim_teams
# MAGIC           |                                         |
# MAGIC   gold_player_career_summary              dim_franchises_2027
# MAGIC           |
# MAGIC   gold_player_pool_2027 (258 API squad players) --- gold_new_faces
# MAGIC ```
# MAGIC
# MAGIC * **4a** `dim_matches`, `dim_players`, `dim_teams`, `fact_ball_by_ball` (pass-through from Silver) and `dim_franchises_2027` (post-retention purses, hand-entered).
# MAGIC * **4b** `dim_players_enriched` (derived role, bowling type bucket, batting hand, career totals) and `gold_player_career_summary` (pre-computed rates – query this instead of aggregating the fact).
# MAGIC * **4c** `gold_new_faces` – squad players with no IPL deliveries, with a factual `background_summary` built only from API facts.
# MAGIC * **4d** `gold_player_pool_2027` – the 2027 player pool = every IPL 2026 squad player from the API, joined to career stats.
# MAGIC * **4e** Views: `gold_bowler_phase_metrics`, `gold_batter_phase_metrics`, `gold_batter_vs_bowler_style`.
# MAGIC * **4f** PK / FK constraints (`RELY`) and comments so Genie knows how tables join.
# MAGIC
# MAGIC Role thresholds: `Batter` >= 60 career balls faced, `Bowler` >= 120 balls bowled, `All-Rounder` both, `Unknown` neither.

# COMMAND ----------

# DBTITLE 1,Gold 4a - Core dimensions and fact
# ==============================================================================
# CELL 12: STEP 4A - GOLD CORE DIMENSIONS, FRANCHISES & SQUAD AVAILABILITY LOCKS
# ==============================================================================
# 1. Materializes core star schema tables (fact_ball_by_ball, dim_matches, etc.)
# 2. Loads official BCCI Nov 18, 2026 purses & open slots from ipl2027_franchises.csv
# 3. Builds dim_player_availability_2027 from ipl2027_player_availability.csv:
#    - Locks 184 RETAINED/TRADED players + MS Dhoni (RETIRED) -> is_auction_eligible = FALSE
#    - Tags remaining 2026 squad players as AVAILABLE -> is_auction_eligible = TRUE

if spark.catalog.tableExists("fact_ball_by_ball"):
    spark.sql("ALTER TABLE fact_ball_by_ball DROP CONSTRAINT IF EXISTS fk_balls_match")

for gold, silver in [("dim_matches", "silver_matches"), ("dim_players", "silver_players"),
                     ("dim_teams", "silver_teams"), ("fact_ball_by_ball", "silver_ball_by_ball")]:
    spark.sql(f"CREATE OR REPLACE TABLE {gold} AS SELECT * FROM {silver}")
    print(f"{gold:<30} {spark.table(gold).count():>8,} rows")

# Load official franchise purses & slot constraints from Volume CSV
save(
    spark.table("bronze_franchises_2027")
    .select(
        F.trim("team_code").alias("team_code"),
        F.trim("team_name").alias("team_name"),
        F.col("retained_players").cast("int").alias("retained_count"),
        F.col("retained_overseas").cast("int").alias("retained_overseas"),
        F.col("total_spent_cr").cast("double").alias("total_spent_cr"),
        F.col("remaining_purse_cr").cast("double").alias("remaining_purse_cr"),
        F.col("open_slots").cast("int").alias("open_slots"),
        F.col("open_overseas_slots").cast("int").alias("open_overseas_slots"),
        F.trim("primary_auction_need").alias("primary_auction_need"),
    )
    .dropDuplicates(["team_code"]),
    "dim_franchises_2027",
)

# Build post-retention availability dimension so Genie blocks players already in squads
spark.sql("""
CREATE OR REPLACE TABLE dim_player_availability_2027 AS
WITH raw_avail AS (
    SELECT
        TRIM(full_name)              AS full_name,
        TRIM(team_code)              AS current_2027_team,
        CAST(is_overseas AS BOOLEAN) AS is_overseas,
        UPPER(TRIM(auction_status))  AS auction_status,
        TRIM(status_note)            AS status_note
    FROM bronze_player_availability
),
resolved_locked AS (
    SELECT
        COALESCE(api.cricsheet_name, sp.player_name, r.full_name) AS cricsheet_name,
        r.full_name,
        r.current_2027_team,
        r.is_overseas,
        r.auction_status,
        r.status_note,
        FALSE AS is_auction_eligible
    FROM raw_avail r
    LEFT JOIN silver_api_players api
        ON LOWER(TRIM(r.full_name)) = LOWER(TRIM(api.api_name))
    LEFT JOIN silver_players sp
        ON LOWER(TRIM(r.full_name)) = LOWER(TRIM(sp.player_full_name))
),
released_pool AS (
    SELECT
        COALESCE(p.cricsheet_name, p.api_name) AS cricsheet_name,
        p.api_name                             AS full_name,
        f.team_code                            AS current_2027_team,
        (p.country <> 'India')                 AS is_overseas,
        'AVAILABLE'                            AS auction_status,
        'Released before Nov 18 2026 deadline - Eligible for IPL 2027 Auction' AS status_note,
        TRUE                                   AS is_auction_eligible
    FROM silver_api_players p
    LEFT JOIN dim_franchises_2027 f
        ON p.team_name = f.team_name
    LEFT ANTI JOIN resolved_locked l
        ON LOWER(TRIM(p.api_name)) = LOWER(TRIM(l.full_name))
        OR (p.cricsheet_name IS NOT NULL AND p.cricsheet_name = l.cricsheet_name)
),
combined AS (
    SELECT * FROM resolved_locked
    UNION ALL
    SELECT * FROM released_pool
)
SELECT
    cricsheet_name,
    FIRST(full_name)           AS full_name,
    FIRST(current_2027_team)   AS current_2027_team,
    FIRST(is_overseas)         AS is_overseas,
    FIRST(auction_status)      AS auction_status,
    FIRST(status_note)         AS status_note,
    FIRST(is_auction_eligible) AS is_auction_eligible
FROM combined
WHERE cricsheet_name IS NOT NULL
GROUP BY cricsheet_name
""")
print(f"{'dim_player_availability_2027':<30} {spark.table('dim_player_availability_2027').count():>8,} rows")

# COMMAND ----------

# DBTITLE 1,Gold 4b - Enriched players and career summary
# ==============================================================================
# CELL 13: STEP 4B - GOLD ENRICHED PLAYERS & PRE-COMPUTED CAREER SUMMARY
# ==============================================================================
# Aggregates 2008-2026 ball-by-ball totals into dim_players_enriched and computes
# weighted career strike rates and economy rates (avoiding divide-by-zero via safe_rate).

fact = spark.table("fact_ball_by_ball")

career_batting = (
    fact.groupBy(F.col("batter_name").alias("player_name"))
    .agg(
        F.sum("is_legal_ball").cast("int").alias("career_balls_faced"),
        F.sum("batter_runs").cast("int").alias("career_runs"),
        F.sum(F.when(F.col("batter_runs").isin(4, 6), 1).otherwise(0)).cast("int").alias("career_boundaries"),
        F.min("season_id").alias("first_season_bat"),
        F.max("season_id").alias("last_season_bat"),
    )
)
career_bowling = (
    fact.groupBy(F.col("bowler_name").alias("player_name"))
    .agg(
        F.sum("is_legal_ball").cast("int").alias("career_balls_bowled"),
        F.sum("bowler_runs_conceded").cast("int").alias("career_runs_conceded"),
        F.sum("is_bowler_wicket").cast("int").alias("career_wickets"),
        F.min("season_id").alias("first_season_bowl"),
        F.max("season_id").alias("last_season_bowl"),
    )
)

zero_cols = ["career_balls_faced", "career_balls_bowled", "career_runs",
             "career_runs_conceded", "career_wickets", "career_boundaries"]

dim_players_enriched = (
    spark.table("silver_players")
    .join(career_batting, "player_name", "left")
    .join(career_bowling, "player_name", "left")
    .fillna(0, subset=zero_cols)
    .withColumn(
        "derived_role",
        F.when((F.col("career_balls_faced") >= 60) & (F.col("career_balls_bowled") >= 120), "All-Rounder")
         .when(F.col("career_balls_bowled") >= 120, "Bowler")
         .when(F.col("career_balls_faced") >= 60, "Batter")
         .otherwise("Unknown"),
    )
    .withColumn(
        "bowling_type",
        F.when(F.col("bowl_style").rlike("^Right arm (Fast|Medium)"), "Right-arm pace")
         .when(F.col("bowl_style").rlike("^Left arm (Fast|Medium)"), "Left-arm pace")
         .when(F.col("bowl_style").rlike("^Right arm Offbreak"), "Off-spin")
         .when(F.col("bowl_style").rlike("^Legbreak"), "Leg-spin")
         .when(F.col("bowl_style").rlike("^(Slow Left arm Orthodox|Left arm Wrist spin)"), "Left-arm spin")
         .when(F.trim(F.col("bowl_style")) != "", "Other"),
    )
    .withColumn(
        "batting_hand",
        F.when(F.lower(F.col("bat_style")).rlike("left"), "Left-hand")
         .when(F.lower(F.col("bat_style")).rlike("right"), "Right-hand"),
    )
    .withColumn("first_season", F.least("first_season_bat", "first_season_bowl"))
    .withColumn("last_season", F.greatest("last_season_bat", "last_season_bowl"))
    .select(
        "player_name", "player_full_name", "batting_hand", "bowling_type", "derived_role",
        "career_balls_faced", "career_runs", "career_boundaries",
        "career_balls_bowled", "career_runs_conceded", "career_wickets",
        "first_season", "last_season",
    )
)
save(dim_players_enriched, "dim_players_enriched")


def safe_rate(numerator: str, denominator: str, scale: float, digits: int):
    return F.round(F.col(numerator) * scale / F.when(F.col(denominator) > 0, F.col(denominator)), digits)


save(
    spark.table("dim_players_enriched")
    .withColumn("career_bat_strike_rate", safe_rate("career_runs", "career_balls_faced", 100.0, 1))
    .withColumn("career_boundary_pct", safe_rate("career_boundaries", "career_balls_faced", 100.0, 1))
    .withColumn("career_economy", safe_rate("career_runs_conceded", "career_balls_bowled", 6.0, 2))
    .withColumn("career_bowl_strike_rate", safe_rate("career_balls_bowled", "career_wickets", 1.0, 1)),
    "gold_player_career_summary",
)

# COMMAND ----------

# DBTITLE 1,Gold 4c - New faces
# ==============================================================================
# CELL 14: STEP 4C - GOLD NEW FACES (UNCAPPED / DEBUTANT PROFILES)
# ==============================================================================
# Uses QUALIFY ROW_NUMBER() to deduplicate API bio records and constructs a factual
# background_summary string so Genie never hallucinates stats for new players.

spark.sql("""
CREATE OR REPLACE TABLE gold_new_faces AS
WITH info AS (
    SELECT * EXCEPT (_ingested_at)
    FROM bronze_api_player_info
    QUALIFY ROW_NUMBER() OVER (PARTITION BY player_id ORDER BY _ingested_at DESC) = 1
),
stats AS (
    SELECT
        player_id,
        MAX(CASE WHEN fn = 'batting' AND match_type = 'test' AND stat = 'm'    THEN TRY_CAST(value AS INT) END) AS test_matches,
        MAX(CASE WHEN fn = 'batting' AND match_type = 'odi'  AND stat = 'm'    THEN TRY_CAST(value AS INT) END) AS odi_matches,
        MAX(CASE WHEN fn = 'batting' AND match_type = 't20i' AND stat = 'm'    THEN TRY_CAST(value AS INT) END) AS t20i_matches,
        MAX(CASE WHEN fn = 'batting' AND match_type = 't20i' AND stat = 'runs' THEN TRY_CAST(value AS INT) END) AS t20i_runs,
        MAX(CASE WHEN fn = 'bowling' AND match_type = 't20i' AND stat = 'wkts' THEN TRY_CAST(value AS INT) END) AS t20i_wickets
    FROM bronze_api_player_stats
    GROUP BY player_id
),
base AS (
    SELECT
        p.api_player_id,
        p.api_name                                 AS player_name,
        p.team_name                                AS ipl_2026_team,
        COALESCE(i.role, p.api_role)               AS role,
        COALESCE(i.batting_style, p.batting_style) AS batting_style,
        COALESCE(i.bowling_style, p.bowling_style) AS bowling_style,
        COALESCE(i.country, p.country)             AS country,
        i.place_of_birth,
        TO_DATE(i.date_of_birth)                   AS date_of_birth,
        FLOOR(MONTHS_BETWEEN(CURRENT_DATE(), TO_DATE(i.date_of_birth)) / 12) AS age,
        COALESCE(s.test_matches, 0)                AS test_matches,
        COALESCE(s.odi_matches, 0)                 AS odi_matches,
        COALESCE(s.t20i_matches, 0)                AS t20i_matches,
        COALESCE(s.t20i_runs, 0)                   AS t20i_runs,
        COALESCE(s.t20i_wickets, 0)                AS t20i_wickets
    FROM silver_api_players p
    LEFT JOIN info  i ON p.api_player_id = i.player_id
    LEFT JOIN stats s ON p.api_player_id = s.player_id
    WHERE p.match_method = 'unmatched'
),
labelled AS (
    SELECT *,
        test_matches + odi_matches + t20i_matches AS international_matches,
        CASE
            WHEN country <> 'India'            THEN 'Overseas - new to IPL'
            WHEN age IS NOT NULL AND age <= 23 THEN 'Uncapped Indian - young star'
            WHEN age IS NULL AND role IS NULL  THEN 'Uncapped Indian - profile incomplete'
            ELSE                                    'Uncapped Indian'
        END AS new_face_category,
        COALESCE(age <= 23, false) AS is_young_star
    FROM base
)
SELECT *,
    concat_ws(' ',
        concat(
            player_name, ' is ',
            CASE WHEN age IN (8, 11, 18) OR age BETWEEN 80 AND 89 THEN 'an' ELSE 'a' END,
            CASE WHEN age IS NOT NULL THEN concat(' ', age, '-year-old') ELSE '' END,
            ' ', COALESCE(lower(role), 'player'), ' from ', country,
            ', in the ', ipl_2026_team, ' squad for IPL 2026.'
        ),
        CASE WHEN place_of_birth IS NOT NULL THEN concat('Born in ', place_of_birth, '.') END,
        CASE WHEN batting_style IS NOT NULL OR bowling_style IS NOT NULL
             THEN concat('Style: ', concat_ws(', ', batting_style, bowling_style), '.') END,
        CASE WHEN international_matches = 0 THEN 'Uncapped at international level.'
             ELSE concat('International experience (as reported by CricketData.org): ',
                         test_matches, ' Tests, ', odi_matches, ' ODIs, ', t20i_matches, ' T20Is.') END,
        'Yet to bowl or face a ball in the IPL (2008-2026 ball-by-ball data).'
    ) AS background_summary
FROM labelled
""")
print(f"{'gold_new_faces':<30} {spark.table('gold_new_faces').count():>8,} rows")

# COMMAND ----------

# DBTITLE 1,Gold 4d - 2027 player pool
# ==============================================================================
# CELL 15: STEP 4D - GOLD 2027 PLAYER POOL WITH POST-RETENTION STATUS
# ==============================================================================
# Joins the 258-player squad pool with dim_player_availability_2027 so every player
# carries auction_status (AVAILABLE vs RETAINED/TRADED/RETIRED) and is_auction_eligible.

spark.sql("""
CREATE OR REPLACE TABLE gold_player_pool_2027 AS
SELECT
    p.api_player_id,
    p.api_name                                            AS player_name,
    p.team_name                                           AS ipl_2026_team,
    COALESCE(av.current_2027_team, f.team_code)           AS current_2027_team,
    COALESCE(av.auction_status, 'AVAILABLE')              AS auction_status,
    COALESCE(av.is_auction_eligible, TRUE)                AS is_auction_eligible,
    COALESCE(av.status_note, 'Eligible for 2027 Auction') AS status_note,
    p.api_role                                            AS role,
    p.batting_style,
    p.bowling_style,
    p.country,
    p.country <> 'India'                                  AS is_overseas,
    p.cricsheet_name,
    p.match_method,
    p.cricsheet_name IS NULL                              AS is_new_face,
    c.first_season                                        AS first_ipl_season,
    c.last_season                                         AS last_ipl_season,
    COALESCE(c.career_balls_faced, 0)                     AS career_balls_faced,
    COALESCE(c.career_runs, 0)                            AS career_runs,
    c.career_bat_strike_rate,
    COALESCE(c.career_balls_bowled, 0)                    AS career_balls_bowled,
    COALESCE(c.career_wickets, 0)                         AS career_wickets,
    c.career_economy,
    nf.age                                                AS new_face_age,
    nf.new_face_category,
    nf.background_summary                                 AS new_face_summary,
    'CricketData.org + BCCI Nov 18 2026 Retentions'       AS pool_source
FROM silver_api_players p
LEFT JOIN dim_franchises_2027 f           ON p.team_name = f.team_name
LEFT JOIN dim_player_availability_2027 av ON COALESCE(p.cricsheet_name, p.api_name) = av.cricsheet_name
LEFT JOIN gold_player_career_summary c    ON p.cricsheet_name = c.player_name
LEFT JOIN gold_new_faces nf               ON p.api_player_id = nf.api_player_id
""")

rows, players = spark.sql("SELECT COUNT(*), COUNT(DISTINCT api_player_id) FROM gold_player_pool_2027").first()
print(f"gold_player_pool_2027: {rows} rows, {players} distinct players")
assert rows == players, "Duplicate players found in gold_player_pool_2027"

# COMMAND ----------

# DBTITLE 1,Gold 4e - Phase and matchup views
# ==============================================================================
# CELL 17: STEP 4F - UNITY CATALOG CONSTRAINTS & METADATA COMMENTS
# ==============================================================================
# Informational RELY constraints and COMMENT ON statements act as semantic metadata
# for Databricks Genie, helping the LLM infer join paths and business rules.

def add_constraint(table: str, name: str, definition: str):
    spark.sql(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {name}")
    spark.sql(f"ALTER TABLE {table} ADD CONSTRAINT {name} {definition}")


spark.sql("ALTER TABLE fact_ball_by_ball DROP CONSTRAINT IF EXISTS fk_balls_match")

for table, key, pk_name in [
    ("dim_matches",                  "match_id",       "pk_dim_matches"),
    ("dim_franchises_2027",          "team_code",      "pk_dim_franchises"),
    ("dim_players_enriched",         "player_name",    "pk_dim_players_enriched"),
    ("gold_player_pool_2027",        "api_player_id",  "pk_gold_player_pool"),
    ("dim_player_availability_2027", "cricsheet_name", "pk_dim_player_avail"),
]:
    spark.sql(f"ALTER TABLE {table} ALTER COLUMN {key} SET NOT NULL")
    add_constraint(table, pk_name, f"PRIMARY KEY ({key}) RELY")

add_constraint("fact_ball_by_ball", "fk_balls_match",
               "FOREIGN KEY (match_id) REFERENCES dim_matches(match_id) RELY")

comments = {
    "TABLE bronze_api_squads":          "Raw CricketData.org API squads for the latest IPL season, one row per player per team.",
    "TABLE fact_ball_by_ball":          "One row per IPL delivery (innings 1-2, no super overs), tagged Powerplay (1-6), Middle (7-15), Death (16-20).",
    "TABLE dim_matches":                "One row per IPL match with cleaned venue, pitch_type and team codes.",
    "TABLE dim_teams":                  "IPL team_id to team name and short code.",
    "TABLE dim_franchises_2027":        "Official IPL 2027 post-retention franchise purses in INR Crores, open squad slots and open overseas slots (Nov 18 2026 BCCI advisory).",
    "TABLE dim_player_availability_2027": "Official IPL 2027 squad lock status. Only players with is_auction_eligible = TRUE and auction_status = AVAILABLE can enter the Dec 16 2026 auction.",
    "TABLE dim_players_enriched":       "All IPL players with derived role (Batter/Bowler/All-Rounder/Unknown), bowling type bucket, batting hand, career totals and first/last season.",
    "TABLE gold_player_career_summary": "One row per IPL player with pre-computed career batting and bowling rates. Query this instead of aggregating the fact table.",
    "TABLE gold_new_faces":             "IPL 2026 squad players (CricketData.org API) with no IPL deliveries in 2008-2026, with age, role, international caps and factual background_summary.",
    "TABLE gold_player_pool_2027":      "IPL 2027 player pool combining CricketData.org squad profiles, Cricsheet career stats, and official BCCI Nov 18 2026 retention/trade availability status.",
    "VIEW gold_bowler_phase_metrics":   "Bowler economy and strike rate by season, match phase and pitch type. Filter is_in_2027_auction_pool = TRUE for eligible auction targets.",
    "VIEW gold_batter_phase_metrics":   "Batter strike rate and boundaries by season, match phase and pitch type. Filter is_in_2027_auction_pool = TRUE for eligible auction targets.",
    "VIEW gold_batter_vs_bowler_style": "Batter runs, strike rate and dismissals against each bucketed bowling type and raw bowler style, by match phase.",
}
for obj, text in comments.items():
    spark.sql(f"COMMENT ON {obj} IS '{text}'")

print("Primary keys, foreign keys, and Genie metadata comments applied.")

# COMMAND ----------

# DBTITLE 1,Gold 4f - Constraints and comments
# ==============================================================================
# CELL 18: STEP 5 - AUTOMATED DATA QUALITY & GUARDRAIL TEST SUITE
# ==============================================================================
# Acts as a CI/CD quality gate: fails loudly if row counts drift, legal balls
# are double-counted across joins, or locked squad players leak into the auction pool.

results = []


def check(name: str, passed: bool, detail: str = ""):
    results.append((name, bool(passed)))
    print(f"{'PASS' if passed else 'FAIL'}  {name:<55} {detail}")


def one(sql: str):
    return spark.sql(sql).first()


# 1. Bronze completeness across all 7 CSVs + API tables
for t in list(CSV_FILES) + ["bronze_api_series", "bronze_api_squads"]:
    n = spark.table(t).count()
    check(f"bronze not empty: {t}", n > 0, f"({n:,} rows)")

# 2. Cricket domain rules in Silver
r = one("SELECT MIN(innings) i_min, MAX(innings) i_max, MIN(over_num) o_min, MAX(over_num) o_max FROM silver_ball_by_ball")
check("innings in 1..2", (r.i_min, r.i_max) == (1, 2), f"({r.i_min}..{r.i_max})")
check("overs in 1..20 (no super overs)", r.o_min == 1 and r.o_max == 20, f"({r.o_min}..{r.o_max})")

ro = one("SELECT COUNT(*) n FROM silver_ball_by_ball WHERE is_bowler_wicket = 1 AND lower(wicket_kind) LIKE '%run out%'").n
check("no run-outs credited to bowlers", ro == 0, f"({ro})")

# 3. Star schema integrity
fact_n = spark.table("fact_ball_by_ball").count()
silver_n = spark.table("silver_ball_by_ball").count()
check("fact rows == silver rows", fact_n == silver_n, f"({fact_n:,})")

orphans = one("SELECT COUNT(*) n FROM fact_ball_by_ball b LEFT ANTI JOIN dim_matches m ON b.match_id = m.match_id").n
check("every delivery has a match", orphans == 0, f"({orphans} orphans)")

# 4. Franchise purses & post-retention squad lock guardrails
n_fr = spark.table("dim_franchises_2027").count()
purse_sum = one("SELECT ROUND(SUM(remaining_purse_cr), 2) s FROM dim_franchises_2027").s
check("10 franchises totaling 297.95 Cr purse", n_fr == 10 and purse_sum == 297.95, f"({n_fr} teams, ₹{purse_sum} Cr)")

locked_cnt = one("SELECT COUNT(*) n FROM dim_player_availability_2027 WHERE is_auction_eligible = FALSE").n
check("185 locked players (184 retained/traded + MS Dhoni)", locked_cnt == 185, f"({locked_cnt})")

bumrah = one("SELECT auction_status, is_auction_eligible FROM dim_player_availability_2027 WHERE cricsheet_name = 'JJ Bumrah'")
check("Jasprit Bumrah blocked from auction (RETAINED)", bumrah is not None and not bumrah.is_auction_eligible, f"({bumrah})")

# 5. View reconciliation (no fan-out / duplicate balls)
fact_legal = one("SELECT SUM(is_legal_ball) n FROM fact_ball_by_ball").n
for view, col in [("gold_bowler_phase_metrics", "legal_balls_bowled"),
                  ("gold_batter_phase_metrics", "legal_balls_faced"),
                  ("gold_batter_vs_bowler_style", "legal_balls_faced")]:
    v = one(f"SELECT SUM({col}) n FROM {view}").n
    check(f"{view} legal balls == fact", v == fact_legal, f"({v:,} vs {fact_legal:,})")

failed = [name for name, ok in results if not ok]
print(f"\nSummary: {len(results) - len(failed)}/{len(results)} checks passed")
assert not failed, f"Failed checks: {failed}"

# COMMAND ----------

# DBTITLE 1,Step 5 - Data quality tests
# MAGIC %md
# MAGIC ## Step 5 – Data quality tests
# MAGIC Every check runs, then the cell **fails** if any check failed – so a broken load can never quietly reach Genie or the dashboard. Each line prints PASS/FAIL with the numbers behind it.

# COMMAND ----------

# DBTITLE 1,Run all data quality tests
results = []


def check(name, passed, detail=""):
    results.append((name, bool(passed)))
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


def one(sql):
    return spark.sql(sql).first()


# Bronze: every source landed with data
for t in list(CSV_FILES) + ["bronze_api_series", "bronze_api_squads"]:
    n = spark.table(t).count()
    check(f"bronze not empty: {t}", n > 0, f"({n:,} rows)")

# Silver ball-by-ball: only innings 1-2, overs 1-20, no rows gained
r = one("SELECT MIN(innings) i_min, MAX(innings) i_max, MIN(over_num) o_min, MAX(over_num) o_max FROM silver_ball_by_ball")
check("innings in 1..2", (r.i_min, r.i_max) == (1, 2), f"({r.i_min}..{r.i_max})")
check("overs in 1..20 (no super overs)", r.o_min == 1 and r.o_max == 20, f"({r.o_min}..{r.o_max})")
bronze_n, silver_n = spark.table("bronze_ball_by_ball").count(), spark.table("silver_ball_by_ball").count()
check("silver <= bronze deliveries", silver_n <= bronze_n, f"({silver_n:,} <= {bronze_n:,})")

# Match phases follow T20 boundaries
bad_phase = one("""SELECT COUNT(*) n FROM silver_ball_by_ball WHERE
    (match_phase = 'Powerplay' AND over_num NOT BETWEEN 1 AND 6) OR
    (match_phase = 'Middle'    AND over_num NOT BETWEEN 7 AND 15) OR
    (match_phase = 'Death'     AND over_num NOT BETWEEN 16 AND 20)""").n
check("match phase boundaries", bad_phase == 0, f"({bad_phase} bad rows)")

# Run-outs never credited to the bowler
ro = one("SELECT COUNT(*) n FROM silver_ball_by_ball WHERE is_bowler_wicket = 1 AND lower(wicket_kind) LIKE '%run out%'").n
check("no run-outs credited to bowlers", ro == 0, f"({ro})")

# Gold fact == silver, and no orphan deliveries
fact_n = spark.table("fact_ball_by_ball").count()
check("fact rows == silver rows", fact_n == silver_n, f"({fact_n:,})")
orphans = one("SELECT COUNT(*) n FROM fact_ball_by_ball b LEFT ANTI JOIN dim_matches m ON b.match_id = m.match_id").n
check("every delivery has a match", orphans == 0, f"({orphans} orphans)")
unmapped = one("SELECT COUNT(*) n FROM fact_ball_by_ball WHERE batting_team_code IS NULL OR bowling_team_code IS NULL").n
check("every delivery has team codes", unmapped == 0, f"({unmapped} unmapped)")

# Franchises: 10 teams, every code exists in dim_teams
n_fr = spark.table("dim_franchises_2027").count()
check("10 franchises", n_fr == 10, f"({n_fr})")
missing = one("SELECT COUNT(*) n FROM dim_franchises_2027 f LEFT ANTI JOIN dim_teams t ON f.team_code = t.team_code").n
check("franchise codes exist in dim_teams", missing == 0, f"({missing} missing)")

# API pool: one row per player, each Cricsheet name used once, every squad player kept
r = one("SELECT COUNT(*) n, COUNT(DISTINCT api_player_id) d FROM gold_player_pool_2027")
squad_players = one("SELECT COUNT(DISTINCT player_id) n FROM bronze_api_squads WHERE player_id IS NOT NULL").n
check("pool: one row per API player", r.n == r.d, f"({r.n} rows, {r.d} players)")
check("pool covers every squad player", r.d == squad_players, f"({r.d} vs {squad_players})")
dup = one("""SELECT COUNT(*) n FROM (SELECT cricsheet_name FROM silver_api_players
             WHERE cricsheet_name IS NOT NULL GROUP BY 1 HAVING COUNT(*) > 1)""").n
check("no Cricsheet name linked twice", dup == 0, f"({dup})")
nf = one("SELECT COUNT(*) n FROM gold_new_faces").n
unmatched = one("SELECT COUNT(*) n FROM silver_api_players WHERE match_method = 'unmatched'").n
check("new faces == unmatched players", nf == unmatched, f"({nf} vs {unmatched})")

# Views reconcile with the fact (no balls lost or double counted by joins)
fact_legal = one("SELECT SUM(is_legal_ball) n FROM fact_ball_by_ball").n
for view, col in [("gold_bowler_phase_metrics", "legal_balls_bowled"),
                  ("gold_batter_phase_metrics", "legal_balls_faced"),
                  ("gold_batter_vs_bowler_style", "legal_balls_faced")]:
    v = one(f"SELECT SUM({col}) n FROM {view}").n
    check(f"{view} legal balls == fact", v == fact_legal, f"({v:,} vs {fact_legal:,})")

# Career summary economy recomputed from the fact for one known bowler
r = one("""SELECT c.career_economy AS summary,
                  CAST(ROUND(SUM(b.bowler_runs_conceded) * 6.0 / SUM(b.is_legal_ball), 2) AS DOUBLE) AS recomputed
           FROM fact_ball_by_ball b JOIN gold_player_career_summary c ON b.bowler_name = c.player_name
           WHERE b.bowler_name = 'TA Boult' GROUP BY c.career_economy""")
check("career economy matches fact (TA Boult)", r is not None and r.summary == r.recomputed,
      f"({r.summary if r else None} vs {r.recomputed if r else None})")

failed = [name for name, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
assert not failed, f"Failed checks: {failed}"

# COMMAND ----------

# DBTITLE 1,What this pipeline gives you
# MAGIC %md
# MAGIC ## What this gives you (and what it does not)
# MAGIC * **Does:** 2008-2026 ball-by-ball history (CSV) + current IPL squads, roles and styles (API), linked through `cricsheet_name`; new faces with factual API backgrounds; Genie-ready views with keys and comments.
# MAGIC * **Does not:** the official 2027 auction registration list (~1,200 players) or base / sold prices – the API does not publish them. Franchise purses in `dim_franchises_2027` are hand-entered.
# MAGIC * **Not built here:** the legacy hand-typed 13-player `dim_auction_pool_2027` (the real pool is `gold_player_pool_2027`). Existing copies of that table are left untouched.