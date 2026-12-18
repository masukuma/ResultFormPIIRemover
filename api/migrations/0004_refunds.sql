-- Refunds and disputes (API.md, "Free forms, packages and billing"). A
-- purchase Stripe refunds, in full or in part, or whose payment is
-- disputed gives back its forms: what is left of them is taken from the
-- account's credits, and what was already used is owed. SQLite changes a
-- CHECK constraint only by rebuilding the table, so both tables are
-- rebuilt, with their rows and indexes (foreign keys are checked before
-- the migration commits).

-- A purchase may now be partially refunded, refunded or disputed; it
-- keeps what Stripe refunded and disputed, the Stripe objects that name
-- its payment, and the forms taken back for it.
CREATE TABLE purchases_new (
    id                       TEXT PRIMARY KEY,
    account_id               TEXT NOT NULL REFERENCES accounts(id),
    method                   TEXT NOT NULL CHECK (method IN ('stripe', 'manual')),
    status                   TEXT NOT NULL CHECK (status IN ('pending', 'paid', 'partially_refunded', 'refunded', 'disputed', 'expired', 'mismatch')),
    packages                 INTEGER NOT NULL CHECK (packages > 0),
    forms                    INTEGER NOT NULL CHECK (forms > 0),
    package_price_cents      INTEGER NOT NULL,
    net_cents                INTEGER NOT NULL,
    card_fee_cents           INTEGER NOT NULL,
    vat_rate_basis_points    INTEGER NOT NULL,
    vat_net_cents            INTEGER NOT NULL,
    vat_card_fee_cents       INTEGER NOT NULL,
    vat_cents                INTEGER NOT NULL,
    total_cents              INTEGER NOT NULL,
    currency                 TEXT NOT NULL DEFAULT 'usd',
    stripe_session_id        TEXT UNIQUE,
    reference                TEXT,
    amount_received_cents    INTEGER,
    currency_received        TEXT,
    created_at               INTEGER NOT NULL,
    paid_at                  INTEGER,
    closed_at                INTEGER,
    -- the payment's PaymentIntent and Charge, which refunds and disputes name
    stripe_payment_intent_id TEXT,
    stripe_charge_id         TEXT,
    -- what Stripe refunded, in all (the charge's amount_refunded)
    refunded_cents           INTEGER NOT NULL DEFAULT 0,
    -- the amount of a dispute that is open or was lost (0 once won)
    disputed_cents           INTEGER NOT NULL DEFAULT 0,
    stripe_dispute_id        TEXT,
    dispute_status           TEXT,
    -- forms taken back from the account for the refunds and the dispute
    forms_taken_back         INTEGER NOT NULL DEFAULT 0
);
INSERT INTO purchases_new (id, account_id, method, status, packages, forms, package_price_cents, net_cents, card_fee_cents, vat_rate_basis_points,
                           vat_net_cents, vat_card_fee_cents, vat_cents, total_cents, currency, stripe_session_id, reference, amount_received_cents,
                           currency_received, created_at, paid_at, closed_at)
    SELECT id, account_id, method, status, packages, forms, package_price_cents, net_cents, card_fee_cents, vat_rate_basis_points,
           vat_net_cents, vat_card_fee_cents, vat_cents, total_cents, currency, stripe_session_id, reference, amount_received_cents,
           currency_received, created_at, paid_at, closed_at
    FROM purchases;
DROP TABLE purchases;
ALTER TABLE purchases_new RENAME TO purchases;
CREATE INDEX purchases_account ON purchases(account_id, id);
CREATE INDEX purchases_payment_intent ON purchases(stripe_payment_intent_id) WHERE stripe_payment_intent_id IS NOT NULL;
CREATE INDEX purchases_charge ON purchases(stripe_charge_id) WHERE stripe_charge_id IS NOT NULL;

-- The ledger gains 'refund' entries: forms taken back for a refunded or
-- disputed purchase (from a lot), or given back as a lot of their own when
-- a dispute is won. A negative entry of no lot is owed: forms counted or
-- taken back that no lot held any more. It lowers the balance, which can
-- go below zero; an account that owes forms starts no job until a
-- purchase or an adjustment covers them.
CREATE TABLE credit_ledger_new (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id  TEXT NOT NULL REFERENCES accounts(id),
    at          INTEGER NOT NULL,
    forms       INTEGER NOT NULL CHECK (forms <> 0),
    kind        TEXT NOT NULL CHECK (kind IN ('purchase', 'job', 'expiry', 'adjustment', 'refund')),
    purchase_id TEXT REFERENCES purchases(id),
    job_id      TEXT REFERENCES jobs(id),
    lot_id      INTEGER REFERENCES credit_ledger(id),
    expires_at  INTEGER,
    actor       TEXT NOT NULL,
    note        TEXT,
    -- a positive entry is a lot; a negative one takes from a lot, or is owed
    CHECK (lot_id IS NULL OR forms < 0)
);
INSERT INTO credit_ledger_new (id, account_id, at, forms, kind, purchase_id, job_id, lot_id, expires_at, actor, note)
    SELECT id, account_id, at, forms, kind, purchase_id, job_id, lot_id, expires_at, actor, note FROM credit_ledger;
DROP TABLE credit_ledger;
ALTER TABLE credit_ledger_new RENAME TO credit_ledger;
CREATE INDEX credit_ledger_account ON credit_ledger(account_id, id);
CREATE INDEX credit_ledger_lot ON credit_ledger(lot_id);
-- a purchase adds its forms once (its refunds name it too)
CREATE UNIQUE INDEX credit_ledger_purchase ON credit_ledger(purchase_id) WHERE purchase_id IS NOT NULL AND kind = 'purchase';
