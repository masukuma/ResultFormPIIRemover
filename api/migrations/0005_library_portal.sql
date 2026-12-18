-- The library as a commission's result-forms portal: browsed by election,
-- then county, constituency, county assembly ward, polling centre and
-- station, with "Reported X of Y" where the election's register of polling
-- stations is loaded.

-- Where each document belongs: read from its manifest when it is published
-- (or, for documents published before, from their stored manifest at the
-- next start: `placed` stays 0 until then).
--   position       PRES, MNA, MCA, GOV, SEN or CWMNA (from the form's number: 34 to 39)
--   series         A (a polling station's form), B (a constituency's or a ward's tally),
--                  C (a county's or the national tally)
--   area_code      the station's 15-digit code for Series A (county 3, constituency 3,
--                  ward 4, centre 3, stream 2); for a tally, the code of the area it
--                  tallies (ward 10 digits, constituency 6, county 3, Kenya '')
--   centre, stream the station's centre (3 digits, within its ward) and stream (2)
--   election_id    the election it belongs to (library_elections.id), or, when no
--                  election claims it, its year ('2022') or 'undated'
--   election_date  the date of its contest, YYYY-MM-DD
ALTER TABLE library_docs ADD COLUMN position TEXT;
ALTER TABLE library_docs ADD COLUMN series TEXT;
ALTER TABLE library_docs ADD COLUMN area_code TEXT;
ALTER TABLE library_docs ADD COLUMN centre TEXT;
ALTER TABLE library_docs ADD COLUMN stream TEXT;
ALTER TABLE library_docs ADD COLUMN election_id TEXT;
ALTER TABLE library_docs ADD COLUMN election_date TEXT;
ALTER TABLE library_docs ADD COLUMN placed INTEGER NOT NULL DEFAULT 0;

-- The browse queries: an area is a range of area codes (its code's
-- prefix), so the centre and the stream are found by the area code; a
-- position filter uses the second index. Both cover what the counts read.
CREATE INDEX library_docs_area ON library_docs(election_id, series, area_code, position, election_date);
CREATE INDEX library_docs_position ON library_docs(election_id, series, position, area_code, election_date);
CREATE INDEX library_docs_station ON library_docs(station);
CREATE INDEX library_docs_unplaced ON library_docs(placed) WHERE placed = 0;

-- Elections, as the operator loads them (PUT /v1/admin/library/elections/{id}).
-- Each contest is a position on a date, everywhere or in named areas:
-- [{"position": "GOV", "date": "2022-08-29", "areas": ["001"]}, ...]
CREATE TABLE library_elections (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('general', 'by-election')),
    is_default    INTEGER NOT NULL DEFAULT 0,
    contests_json TEXT NOT NULL,
    updated_at    INTEGER NOT NULL
);

-- An election's register of polling stations
-- (PUT /v1/admin/library/elections/{id}/register).
CREATE TABLE library_stations (
    election_id TEXT NOT NULL REFERENCES library_elections(id) ON DELETE CASCADE,
    -- 15 digits
    code        TEXT NOT NULL,
    -- as the register names it ("BOMU PRIMARY SCHOOL 01"); else its centre's name and stream
    name        TEXT,
    voters      INTEGER,
    PRIMARY KEY (election_id, code)
) WITHOUT ROWID;

-- The names of the register's areas: county (code 3 digits), constituency
-- (6), ward (10) and polling centre (13), with how many stations each has.
CREATE TABLE library_areas (
    election_id TEXT NOT NULL REFERENCES library_elections(id) ON DELETE CASCADE,
    level       INTEGER NOT NULL,
    code        TEXT NOT NULL,
    name        TEXT NOT NULL,
    stations    INTEGER NOT NULL,
    PRIMARY KEY (election_id, level, code)
) WITHOUT ROWID;
CREATE INDEX library_areas_code ON library_areas(level, code);

-- Every form an election with a register expects: one per station and
-- position contested there (Series A), one per tally area (B and C); and
-- the document that reports it, if one does. Rebuilt when the election or
-- its register changes; kept in step as documents are published and taken
-- down.
CREATE TABLE library_slots (
    election_id   TEXT NOT NULL REFERENCES library_elections(id) ON DELETE CASCADE,
    series        TEXT NOT NULL,
    area_code     TEXT NOT NULL,
    position      TEXT NOT NULL,
    election_date TEXT NOT NULL,
    doc_id        TEXT,
    PRIMARY KEY (election_id, series, area_code, position)
) WITHOUT ROWID;
CREATE INDEX library_slots_position ON library_slots(election_id, series, position, area_code, election_date, doc_id);
CREATE INDEX library_slots_doc ON library_slots(doc_id) WHERE doc_id IS NOT NULL;

-- A number that changes whenever what the browse pages show may have
-- changed (their ETag, and the server's cache of them).
CREATE TABLE library_meta (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
INSERT INTO library_meta (key, value) VALUES ('generation', 0), ('withdrawn', 0);
CREATE TRIGGER library_docs_added AFTER INSERT ON library_docs
BEGIN
    UPDATE library_meta SET value = value + 1 WHERE key = 'generation';
END;
CREATE TRIGGER library_docs_removed AFTER DELETE ON library_docs
BEGIN
    UPDATE library_meta SET value = value + 1 WHERE key IN ('generation', 'withdrawn');
END;
CREATE TRIGGER library_docs_moved AFTER UPDATE OF title, position, series, area_code, election_id, election_date ON library_docs
BEGIN
    UPDATE library_meta SET value = value + 1 WHERE key = 'generation';
END;
