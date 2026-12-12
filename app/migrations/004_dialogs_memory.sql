-- Invalidate old model history on memory edits without erasing the user's transcript.
ALTER TABLE identities ADD COLUMN memory_epoch bigint NOT NULL DEFAULT 0;
ALTER TABLE requests
    ADD COLUMN memory_epoch bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now(),
    ADD COLUMN finished_at timestamptz,
    ADD COLUMN trace_id uuid REFERENCES retrieval_traces,
    ADD COLUMN sources jsonb NOT NULL DEFAULT '[]';

CREATE UNIQUE INDEX single_message_per_role ON messages (request_id, role);
CREATE INDEX dialog_history ON requests (dialog_id, created_at DESC);
CREATE INDEX user_dialogs ON dialogs (user_id, created_at DESC);
