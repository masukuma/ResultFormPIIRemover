-- The public library: the released forms of jobs that asked to be shown
-- there ("library": true, from an account in LIBRARY_PUBLISHERS). Each
-- document keeps, under data/library/{id}/, the page images of its original
-- and of its redacted PDF, the redacted PDF itself (the only download) and
-- its manifest. Documents stay until they are taken down.

CREATE TABLE library_docs (
    id            TEXT PRIMARY KEY,
    account_id    TEXT NOT NULL REFERENCES accounts(id),
    job_id        TEXT NOT NULL REFERENCES jobs(id),
    -- the redacted PDF's path under the job's published folder
    unit          TEXT NOT NULL,
    title         TEXT NOT NULL,
    form          TEXT,
    election      TEXT,
    year          TEXT,
    county        TEXT,
    constituency  TEXT,
    ward          TEXT,
    station       TEXT,
    captured_at   TEXT,
    source_name   TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    pdf_sha256    TEXT NOT NULL,
    pdf_bytes     INTEGER NOT NULL,
    -- fields masked, by kind: {"signature": n, "id": n, "phone": n, "other": n}
    masked_json   TEXT NOT NULL,
    -- page sizes: {"original": [[w, h], ...], "redacted": [[w, h], ...]}
    pages_json    TEXT NOT NULL,
    views         INTEGER NOT NULL DEFAULT 0,
    downloads     INTEGER NOT NULL DEFAULT 0,
    published_at  INTEGER NOT NULL,
    UNIQUE (job_id, unit)
);
CREATE INDEX library_docs_published ON library_docs(published_at, id);
CREATE INDEX library_docs_account ON library_docs(account_id, id);

-- Full-text search over each document's title and its description.
CREATE VIRTUAL TABLE library_search USING fts5(doc_id UNINDEXED, title, body, tokenize = 'unicode61');
