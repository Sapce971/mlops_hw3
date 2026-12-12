-- Delivery ends after the dialog transaction, including on a replay or disconnect.
CREATE TABLE request_metrics (
    trace_id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    user_id text NOT NULL REFERENCES identities(user_id),
    details jsonb NOT NULL
);
CREATE INDEX request_metrics_time ON request_metrics (created_at);
