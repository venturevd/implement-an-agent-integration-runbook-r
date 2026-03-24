# Step 1: Create main router module

**File to create:** `agent_runbook_router.py`
**Estimated size:** ~80 lines

## Instructions

Implement the core logic for routing failed/low-confidence agent runs to appropriate runbooks and QA workflows. The module should accept inputs including run bundle references, tool-call diffs, and runbook catalog metadata. It should determine the most appropriate runbook and QA path based on failure mode signals.

## Verification

Run: `python3 agent_runbook_router.py --help`
