CREATE TABLE fixtures (
    fixture_id INTEGER PRIMARY KEY,
    league_id INTEGER NOT NULL,
    season INTEGER NOT NULL,
    kickoff_utc TEXT NOT NULL,
    home_team_id INTEGER NOT NULL,
    away_team_id INTEGER NOT NULL,
    referee TEXT,
    status TEXT NOT NULL
);

CREATE INDEX idx_fixtures_league_season ON fixtures (league_id, season);

CREATE TABLE player_match (
    fixture_id INTEGER NOT NULL REFERENCES fixtures (fixture_id),
    player_id INTEGER NOT NULL,
    player_name TEXT NOT NULL,
    team_id INTEGER NOT NULL,
    position TEXT,
    minutes INTEGER,
    fouls_committed INTEGER,
    fouls_drawn INTEGER,
    committed_was_null INTEGER NOT NULL CHECK (committed_was_null IN (0, 1)),
    PRIMARY KEY (fixture_id, player_id)
);

CREATE TABLE league_seasons (
    league_id INTEGER NOT NULL,
    season INTEGER NOT NULL,
    fixtures_listed_at TEXT NOT NULL,
    PRIMARY KEY (league_id, season)
);

CREATE TABLE fixture_ingest (
    fixture_id INTEGER PRIMARY KEY REFERENCES fixtures (fixture_id),
    fetched_at TEXT NOT NULL,
    n_players INTEGER NOT NULL
);

CREATE TABLE api_quota (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    requests_limit INTEGER,
    requests_remaining INTEGER NOT NULL,
    observed_at TEXT NOT NULL
);
