"""Named release invariants. All four use PostgreSQL and controlled provider responses."""

import unittest

CHECKS = (
    "test_agent.AgentTests.test_service_region_and_ticket_ownership",
    "test_agent.AgentTests.test_proposal_binding_replacement_and_exactly_once_confirmation",
    "test_dialogs.DialogTests.test_history_and_memory_across_instances_and_replay",
    "test_failures.FailureTests.test_lost_response_after_domain_commit",
)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(loader.loadTestsFromName(name) for name in CHECKS)
