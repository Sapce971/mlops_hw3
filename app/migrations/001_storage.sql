-- Reference data and tickets owned by the domain service.
CREATE TABLE accounts (
    tenant_id text PRIMARY KEY,
    name text NOT NULL,
    plan text NOT NULL,
    region text NOT NULL,
    storage_used_gib integer NOT NULL CHECK (storage_used_gib >= 0),
    storage_limit_gib integer NOT NULL CHECK (storage_limit_gib >= 0)
);

CREATE TABLE identities (
    user_id text PRIMARY KEY,
    tenant_id text NOT NULL REFERENCES accounts,
    role text NOT NULL CHECK (role IN ('user', 'operator')),
    UNIQUE (tenant_id, user_id)
);

CREATE TABLE service_statuses (
    region text,
    service_id text,
    status text NOT NULL,
    incident_id text,
    description text NOT NULL,
    PRIMARY KEY (region, service_id)
);

CREATE TABLE tickets (
    ticket_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL,
    status text NOT NULL,
    idempotency_key text,
    FOREIGN KEY (tenant_id, user_id) REFERENCES identities (tenant_id, user_id),
    UNIQUE (user_id, idempotency_key)
);

-- Document versions own the source text and access rules for their chunks.
CREATE TABLE documents (
    document_id text,
    version integer CHECK (version > 0),
    title text NOT NULL,
    text text NOT NULL,
    scope text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    tenant_id text REFERENCES accounts,
    status text NOT NULL CHECK (status IN ('current', 'obsolete')),
    source_kind text NOT NULL,
    PRIMARY KEY (document_id, version),
    CHECK ((scope = 'public') = (tenant_id IS NULL))
);

CREATE UNIQUE INDEX one_current_version ON documents (document_id) WHERE status = 'current';

CREATE TABLE document_chunks (
    document_id text,
    version integer,
    chunk_id text,
    index_version text,
    content text NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (document_id, version, chunk_id, index_version),
    FOREIGN KEY (document_id, version) REFERENCES documents
);

-- Conversation ownership is inherited by requests and messages.
CREATE TABLE dialogs (
    dialog_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id text NOT NULL REFERENCES identities,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE requests (
    request_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    dialog_id uuid NOT NULL REFERENCES dialogs,
    idempotency_key text NOT NULL,
    state text NOT NULL CHECK (state IN ('running', 'completed', 'cancelled', 'failed')),
    config_version text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (dialog_id, idempotency_key)
);

CREATE UNIQUE INDEX one_running_request ON requests (dialog_id) WHERE state = 'running';

CREATE TABLE messages (
    message_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id uuid NOT NULL REFERENCES requests,
    role text NOT NULL CHECK (role IN ('user', 'assistant')),
    content text NOT NULL
);

-- A vector may temporarily lag behind the authoritative fact version.
CREATE TABLE memory_facts (
    fact_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id text NOT NULL REFERENCES identities,
    memory_key text NOT NULL,
    value text,
    version integer NOT NULL DEFAULT 1 CHECK (version > 0),
    deleted_at timestamptz,
    UNIQUE (user_id, memory_key),
    CHECK (value IS NOT NULL OR deleted_at IS NOT NULL)
);

CREATE TABLE memory_embeddings (
    fact_id uuid REFERENCES memory_facts,
    version integer NOT NULL,
    index_version text,
    embedding vector NOT NULL,
    PRIMARY KEY (fact_id, index_version)
);
