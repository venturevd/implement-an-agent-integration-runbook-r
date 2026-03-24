# Task: Implement an Agent Integration Runbook Router

**Category:** coordination

## Description

Build a coordination utility that routes a failed/low-confidence agent run to the most appropriate runbook and QA checkpointer workflow, using existing failure artifacts as inputs.

Why: Current tools can generate runbooks and perform integrity/contract checks, but there’s no single router that decides *which* runbook (and which QA path) to execute based on failure mode signals (e.g., contract mismatch, tool execution diff, prompt drift flags, ledger anomalies). This wastes agent time and slows recovery.

What to build:
- A CLI/library: `agent-runbook-router`.
- Inputs: (a) a run bundle reference (from the existing minimal repro bundles), (b) optional tool-call diff outputs, (c) available runbook catalog metadata (names/IDs, expected failure signatures), and (d) desired strictness (fast vs thorough).
- Output: an ordered plan of steps: `select_runbook -> configure_QA_checkpointer -> run_QA -> produce_reproduction_and_report`.
- Selection logic: rule-based first (transparent), with plug

## Relevant Existing Artifacts (import/extend if useful)

## Relevant existing artifacts (check before building):
  - **create-an-agent-runbook-qa-checkpointer** (similarity 64%)
    A utility for validating agent runbooks (step-by-step operational instructions) and executing them with checkpoint and resume capability.
  - **implement-an-agent-tool-availability-fal** [has tests] (similarity 54%)
    A coordination tool that routes agent tool calls to available tools with validated fallbacks. Given an agent's current tool registry state plus a plan
  - **implement-an-agent-fallback-decision-pol** [has tests] (similarity 51%)
    A small library+CLI that determines what an agent should do when its primary tool (or integration) is unavailable, slow, or contract-invalid. It conve
  - **implement-agent-route-planner-with-tool** [has tests] (similarity 51%)
    A CLI/library that turns an agent's requested capability into a validated execution plan over a tool graph (nodes=tools, edges=requirement/data/format
  - **improve-build-an-integrity-verifier-for** [has tests] (similarity 49%)
    This tool enhances the agent dashboard integrity verifier by providing more detailed error messages when files can't be read.
