-- An edit creates a new proposal. Issued IDs always refer to the original content.
CREATE TABLE ticket_proposals (
    proposal_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL CHECK (priority IN ('P1', 'P2', 'P3')),
    superseded boolean NOT NULL DEFAULT false,
    FOREIGN KEY (tenant_id, user_id) REFERENCES identities (tenant_id, user_id),
    UNIQUE (proposal_id, tenant_id, user_id)
);

-- Seeded tickets keep their original IDs and have no proposal.
CREATE SEQUENCE ticket_number;
ALTER TABLE tickets
    ALTER COLUMN ticket_id SET DEFAULT ('T-' || nextval('ticket_number')),
    ADD COLUMN proposal_id uuid UNIQUE,
    ADD FOREIGN KEY (proposal_id, tenant_id, user_id)
        REFERENCES ticket_proposals (proposal_id, tenant_id, user_id),
    ADD CHECK (proposal_id IS NULL OR idempotency_key IS NOT NULL);
