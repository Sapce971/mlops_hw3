-- The domain owns immutable proposals. Keep the precise version shown in each turn.
ALTER TABLE requests
    ADD COLUMN proposal jsonb,
    ADD COLUMN proposal_state text CHECK (proposal_state IN ('pending', 'replaced', 'confirmed')),
    ADD CHECK ((proposal IS NULL) = (proposal_state IS NULL));

CREATE UNIQUE INDEX one_pending_proposal ON requests (dialog_id)
    WHERE proposal_state = 'pending';
CREATE UNIQUE INDEX proposal_request ON requests ((proposal->>'proposal_id'))
    WHERE proposal IS NOT NULL;
