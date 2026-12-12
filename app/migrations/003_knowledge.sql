-- Offsets are zero-based Unicode character positions in documents.text.
ALTER TABLE document_chunks
    ADD COLUMN start_pos integer NOT NULL CHECK (start_pos >= 0),
    ADD COLUMN end_pos integer NOT NULL,
    ADD CHECK (end_pos > start_pos AND end_pos - start_pos = char_length(content));

-- Publish a complete index together with its document versions in one transaction.
CREATE TABLE knowledge_index (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    index_version text NOT NULL,
    corpus_version text NOT NULL,
    dimensions integer NOT NULL CHECK (dimensions > 0)
);

CREATE TABLE retrieval_traces (
    trace_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at timestamptz NOT NULL DEFAULT now(),
    details jsonb NOT NULL
);
