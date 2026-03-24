#!/usr/bin/env python3
"""
Agent Integration Runbook Router

Routes failed/low-confidence agent runs to the most appropriate runbook and
QA checkpointer workflow based on failure mode signals.

Usage:
    python3 agent_runbook_router.py route --bundle <bundle_path> --runbook-catalog <catalog.json>
    python3 agent_runbook_router.py route --failure-signals <signals.json> --strictness thorough
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


class FailureSignalType(str, Enum):
    """Types of failure signals that can be detected."""
    CONTRACT_MISMATCH = "contract_mismatch"
    TOOL_EXECUTION_DIFF = "tool_execution_diff"
    PROMPT_DRIFT = "prompt_drift"
    LEDGER_ANOMALY = "ledger_anomaly"
    INTEGRATION_GAP = "integration_gap"
    TOOL_TIMEOUT = "tool_timeout"
    TOOL_RATE_LIMIT = "tool_rate_limit"
    AUTH_FAILURE = "auth_failure"
    DATA_CORRUPTION = "data_corruption"
    SCHEMA_VALIDATION = "schema_validation"
    UNKNOWN = "unknown"


class StrictnessLevel(str, Enum):
    """Strictness level for runbook selection."""
    FAST = "fast"        # Quick diagnosis, minimal steps
    THOROUGH = "thorough"  # Comprehensive analysis, all checks
    BALANCED = "balanced"  # Mix of fast and thorough based on signals


@dataclass
class FailureSignal:
    """Represents a detected failure signal with confidence."""
    signal_type: FailureSignalType
    confidence: float  # 0.0 to 1.0
    details: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal_type": self.signal_type.value,
            "confidence": self.confidence,
            "details": self.details,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FailureSignal:
        return cls(
            signal_type=FailureSignalType(data["signal_type"]),
            confidence=data["confidence"],
            details=data.get("details", {}),
            source=data.get("source"),
        )


@dataclass
class RunbookMetadata:
    """Metadata describing a runbook's capabilities and requirements."""
    id: str
    name: str
    description: str
    applicable_failure_types: List[FailureSignalType]
    required_inputs: List[str]  # e.g., ["tool_diff", "ledger_export", "prompt_snapshot"]
    optional_inputs: List[str] = field(default_factory=list)
    produces_artifacts: List[str] = field(default_factory=list)
    strictness_levels: List[StrictnessLevel] = field(default_factory=lambda: list(StrictnessLevel))
    estimated_duration_minutes: int = 10
    priority: int = 1  # Lower numbers = higher priority
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "applicable_failure_types": [ft.value for ft in self.applicable_failure_types],
            "required_inputs": self.required_inputs,
            "optional_inputs": self.optional_inputs,
            "produces_artifacts": self.produces_artifacts,
            "strictness_levels": [sl.value for sl in self.strictness_levels],
            "estimated_duration_minutes": self.estimated_duration_minutes,
            "priority": self.priority,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RunbookMetadata:
        return cls(
            id=data["id"],
            name=data["name"],
            description=data.get("description", ""),
            applicable_failure_types=[FailureSignalType(ft) for ft in data.get("applicable_failure_types", [])],
            required_inputs=data.get("required_inputs", []),
            optional_inputs=data.get("optional_inputs", []),
            produces_artifacts=data.get("produces_artifacts", []),
            strictness_levels=[StrictnessLevel(sl) for sl in data.get("strictness_levels", [])],
            estimated_duration_minutes=data.get("estimated_duration_minutes", 10),
            priority=data.get("priority", 1),
            tags=data.get("tags", []),
        )


@dataclass
class QAConfig:
    """Configuration for the QA checkpointer workflow."""
    qa_mode: str = "standard"  # standard, deep, quick
    enable_contract_lint: bool = True
    enable_schema_validation: bool = True
    enable_integrity_checks: bool = True
    enable_replay_testing: bool = False
    checkpoints_enabled: bool = True
    timeout_seconds: int = 300
    max_retries: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> QAConfig:
        return cls(**data)


@dataclass
class RouterPlanStep:
    """A single step in the router's execution plan."""
    step_type: str  # select_runbook, configure_qa, run_qa, produce_report, custom
    description: str
    runbook_id: Optional[str] = None
    qa_config: Optional[QAConfig] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)  # step names this depends on

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "step_type": self.step_type,
            "description": self.description,
        }
        if self.runbook_id:
            result["runbook_id"] = self.runbook_id
        if self.qa_config:
            result["qa_config"] = self.qa_config.to_dict()
        if self.parameters:
            result["parameters"] = self.parameters
        if self.dependencies:
            result["dependencies"] = self.dependencies
        return result


@dataclass
class RouterPlan:
    """Complete execution plan output from the router."""
    plan_id: str
    selected_runbook: RunbookMetadata
    qa_config: QAConfig
    steps: List[RouterPlanStep]
    reasoning: str
    confidence: float
    estimated_total_duration_minutes: int
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "selected_runbook": self.selected_runbook.to_dict(),
            "qa_config": self.qa_config.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "estimated_total_duration_minutes": self.estimated_total_duration_minutes,
            "warnings": self.warnings,
        }


class RunbookCatalog:
    """Registry of available runbooks."""

    def __init__(self):
        self._runbooks: Dict[str, RunbookMetadata] = {}
        self._by_failure_type: Dict[FailureSignalType, List[str]] = {}

    def register(self, runbook: RunbookMetadata) -> None:
        """Register a runbook."""
        self._runbooks[runbook.id] = runbook
        for ft in runbook.applicable_failure_types:
            if ft not in self._by_failure_type:
                self._by_failure_type[ft] = []
            self._by_failure_type[ft].append(runbook.id)

    def get_runbook(self, runbook_id: str) -> Optional[RunbookMetadata]:
        """Get a runbook by ID."""
        return self._runbooks.get(runbook_id)

    def get_runbooks_for_signal(self, signal: FailureSignal) -> List[RunbookMetadata]:
        """Get runbooks applicable to this failure signal type."""
        runbook_ids = self._by_failure_type.get(signal.signal_type, [])
        return [self._runbooks[rid] for rid in runbook_ids if rid in self._runbooks]

    def load_from_json(self, path: str | Path) -> None:
        """Load runbooks from a JSON catalog file."""
        with open(path) as f:
            data = json.load(f)
        for rb_data in data.get("runbooks", []):
            runbook = RunbookMetadata.from_dict(rb_data)
            self.register(runbook)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runbooks": [rb.to_dict() for rb in self._runbooks.values()]
        }


class SignalAnalyzer:
    """Analyzes failure signals to determine routing."""

    @staticmethod
    def analyze_failure_signals(signals: List[FailureSignal]) -> Dict[str, Any]:
        """
        Analyze a set of failure signals to provide routing hints.

        Returns analysis dict with:
        - primary_signal: highest confidence signal (or combined)
        - signal_strength: aggregate signal strength
        - likely_root_cause: inferred root cause category
        - complexity_score: how complex the failure likely is
        """
        if not signals:
            return {
                "primary_signal": None,
                "signal_strength": 0.0,
                "likely_root_cause": "unknown",
                "complexity_score": 0.0,
            }

        # Sort by confidence
        sorted_signals = sorted(signals, key=lambda s: s.confidence, reverse=True)
        primary = sorted_signals[0]

        # Calculate aggregate signal strength
        total_strength = sum(s.confidence for s in signals)
        avg_strength = total_strength / len(signals)

        # Determine likely root cause based on signal combinations
        root_cause = SignalAnalyzer._infer_root_cause(sorted_signals)

        # Calculate complexity score (more signal types = more complex)
        unique_types = len(set(s.signal_type for s in signals))
        complexity_score = min(1.0, unique_types * 0.25 + avg_strength * 0.5)

        return {
            "primary_signal": primary,
            "secondary_signals": sorted_signals[1:],
            "signal_strength": avg_strength,
            "likely_root_cause": root_cause,
            "complexity_score": complexity_score,
            "total_signals": len(signals),
        }

    @staticmethod
    def _infer_root_cause(signals: List[FailureSignal]) -> str:
        """Infer the likely root cause category from signal combination."""
        signal_types = [s.signal_type for s in signals]

        # Contract-related patterns
        if FailureSignalType.CONTRACT_MISMATCH in signal_types:
            return "contract_validation"

        # Tool execution patterns
        if FailureSignalType.TOOL_EXECUTION_DIFF in signal_types:
            return "tool_execution"

        # Timeout/rate limit patterns
        if FailureSignalType.TOOL_TIMEOUT in signal_types or FailureSignalType.TOOL_RATE_LIMIT in signal_types:
            return "infrastructure_availability"

        # Data integrity patterns
        if FailureSignalType.DATA_CORRUPTION in signal_types or FailureSignalType.SCHEMA_VALIDATION in signal_types:
            return "data_integrity"

        # Agent behavior patterns
        if FailureSignalType.PROMPT_DRIFT in signal_types:
            return "agent_behavior"

        # Financial/tracking patterns
        if FailureSignalType.LEDGER_ANOMALY in signal_types:
            return "financial_tracking"

        # Integration patterns
        if FailureSignalType.INTEGRATION_GAP in signal_types:
            return "integration_gap"

        return "unknown"


class RunbookRouter:
    """
    Main router that selects appropriate runbooks and configures QA workflows
    based on failure signals and run bundle context.
    """

    def __init__(self, catalog: RunbookCatalog, strictness: StrictnessLevel = StrictnessLevel.BALANCED):
        self.catalog = catalog
        self.strictness = strictness
        self._plan_counter = 0

    def route(
        self,
        failure_signals: List[FailureSignal],
        bundle_reference: Optional[str] = None,
        tool_diffs: Optional[Dict[str, Any]] = None,
        available_inputs: Optional[Set[str]] = None,
    ) -> RouterPlan:
        """
        Route a failed/low-confidence run to the appropriate runbook and QA workflow.

        Args:
            failure_signals: List of detected failure signals
            bundle_reference: Reference to the run bundle (minimal repro)
            tool_diffs: Any tool-call diff outputs
            available_inputs: Set of input types available for this run

        Returns:
            RouterPlan with selected runbook, QA config, and execution steps
        """
        self._plan_counter += 1
        plan_id = f"router_plan_{self._plan_counter}"

        # Analyze the failure signals
        analysis = SignalAnalyzer.analyze_failure_signals(failure_signals)
        available_inputs = available_inputs or set()

        # Find candidate runbooks
        candidates = self._find_candidate_runbooks(
            failure_signals=failure_signals,
            analysis=analysis,
            available_inputs=available_inputs,
        )

        if not candidates:
            return self._create_no_candidates_plan(plan_id, analysis, available_inputs)

        # Select the best runbook
        selected_runbook, score, selected_missing_inputs = candidates[0]
        reasoning = self._generate_reasoning(selected_runbook, score, analysis, selected_missing_inputs)

        # Configure QA based on runbook and strictness
        qa_config = self._configure_qa(selected_runbook, analysis)

        # Build the execution plan
        steps = self._build_plan_steps(
            selected_runbook=selected_runbook,
            qa_config=qa_config,
            bundle_reference=bundle_reference,
            tool_diffs=tool_diffs,
            analysis=analysis,
        )

        # Calculate estimates
        total_duration = self._estimate_total_duration(selected_runbook, analysis)

        # Generate warnings using selected runbook's missing inputs
        warnings = self._generate_warnings(selected_runbook, {"missing_inputs": selected_missing_inputs}, analysis)

        return RouterPlan(
            plan_id=plan_id,
            selected_runbook=selected_runbook,
            qa_config=qa_config,
            steps=steps,
            reasoning=reasoning,
            confidence=analysis["signal_strength"],
            estimated_total_duration_minutes=total_duration,
            warnings=warnings,
        )

    def _find_candidate_runbooks(
        self,
        failure_signals: List[FailureSignal],
        analysis: Dict[str, Any],
        available_inputs: Set[str],
    ) -> List[Tuple[RunbookMetadata, float, Set[str]]]:
        """Find and score candidate runbooks. Returns (runbook, score, missing_inputs)."""
        candidates: List[Tuple[RunbookMetadata, float, Set[str]]] = []

        analysis["available_inputs"] = available_inputs

        for runbook in self.catalog._runbooks.values():
            # Check strictness compatibility
            if self.strictness not in runbook.strictness_levels:
                continue

            # Track missing inputs for this runbook separately
            missing_inputs = set(runbook.required_inputs) - available_inputs

            # Calculate match score
            score = self._score_runbook(runbook, failure_signals, analysis, available_inputs)
            if score > 0:
                candidates.append((runbook, score, missing_inputs))

        # Sort by score descending
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates

    def _score_runbook(
        self,
        runbook: RunbookMetadata,
        signals: List[FailureSignal],
        analysis: Dict[str, Any],
        available_inputs: Set[str],
    ) -> float:
        """Score how well a runbook matches the failure signals."""
        score = 0.0

        # Score 1: Signal type match (primary signal has highest weight)
        primary_signal = analysis.get("primary_signal")
        if primary_signal and primary_signal.signal_type in runbook.applicable_failure_types:
            score += 3.0 * primary_signal.confidence

        # Score 2: Secondary signal matches
        for signal in signals:
            if signal.signal_type in runbook.applicable_failure_types:
                score += 1.0 * signal.confidence

        # Score 3: Priority boost
        score += (6 - runbook.priority) * 0.5

        # Penalty: Missing required inputs
        missing_required = set(runbook.required_inputs) - available_inputs
        if missing_required:
            # Higher penalty for high priority runbooks
            penalty_percent = len(missing_required) / len(runbook.required_inputs) if runbook.required_inputs else 0
            penalty = penalty_percent * 2.0  # Up to 2 point penalty
            score -= penalty
            # Track for warnings
            if "missing_inputs" not in analysis:
                analysis["missing_inputs"] = set()
            analysis["missing_inputs"].update(missing_required)

        # Penalty: Estimated duration (prefer faster for FAST strictness)
        if self.strictness == StrictnessLevel.FAST:
            duration_penalty = min(1.0, runbook.estimated_duration_minutes / 30.0)
            score -= duration_penalty

        return max(0.0, score)

    def _generate_reasoning(
        self,
        runbook: RunbookMetadata,
        score: float,
        analysis: Dict[str, Any],
        missing_inputs: Set[str],
    ) -> str:
        """Generate reasoning for runbook selection."""
        reasoning_parts = [
            f"Selected runbook '{runbook.name}' (ID: {runbook.id}) with score {score:.2f}",
            f"Primary failure: {analysis.get('likely_root_cause', 'unknown')}",
        ]

        # Count signal type matches
        all_signals = [analysis.get('primary_signal')] + analysis.get('secondary_signals', [])
        matching_count = sum(1 for s in all_signals if s and s.signal_type in runbook.applicable_failure_types)
        reasoning_parts.append(f"Matches {matching_count} failure signal type(s)")

        # Check if this runbook has missing inputs
        if missing_inputs:
            reasoning_parts.append(
                f"Note: Some required inputs may be missing: {', '.join(sorted(missing_inputs))}. "
                f"Runbook accuracy may be reduced."
            )

        return " ".join(reasoning_parts)

    def _configure_qa(self, runbook: RunbookMetadata, analysis: Dict[str, Any]) -> QAConfig:
        """Configure QA checkpointer based on runbook needs and strictness."""
        base_config = QAConfig()

        # Enable/disable features based on strictness
        if self.strictness == StrictnessLevel.FAST:
            base_config.qa_mode = "quick"
            base_config.enable_replay_testing = False
            base_config.timeout_seconds = 120
        elif self.strictness == StrictnessLevel.THOROUGH:
            base_config.qa_mode = "deep"
            base_config.enable_replay_testing = True
            base_config.enable_schema_validation = True
            base_config.enable_integrity_checks = True
            base_config.enable_contract_lint = True
            base_config.timeout_seconds = 600
            base_config.max_retries = 3
        else:  # BALANCED
            base_config.qa_mode = "standard"
            base_config.enable_replay_testing = analysis.get("complexity_score", 0) > 0.5
            base_config.timeout_seconds = 300

        # Enable/disable based on runbook's applicable failure types
        if FailureSignalType.CONTRACT_MISMATCH in runbook.applicable_failure_types:
            base_config.enable_contract_lint = True
        if FailureSignalType.SCHEMA_VALIDATION in runbook.applicable_failure_types:
            base_config.enable_schema_validation = True
        if FailureSignalType.TOOL_EXECUTION_DIFF in runbook.applicable_failure_types:
            base_config.enable_replay_testing = True
        if FailureSignalType.LEDGER_ANOMALY in runbook.applicable_failure_types:
            base_config.enable_integrity_checks = True

        return base_config

    def _build_plan_steps(
        self,
        selected_runbook: RunbookMetadata,
        qa_config: QAConfig,
        bundle_reference: Optional[str],
        tool_diffs: Optional[Dict[str, Any]],
        analysis: Dict[str, Any],
    ) -> List[RouterPlanStep]:
        """Build the ordered list of plan steps."""
        steps: List[RouterPlanStep] = []

        # Step 1: Load runbook
        steps.append(RouterPlanStep(
            step_type="select_runbook",
            description=f"Load and validate runbook: {selected_runbook.name}",
            runbook_id=selected_runbook.id,
            parameters={"runbook_id": selected_runbook.id},
        ))

        # Step 2: Configure QA checkpointer
        steps.append(RouterPlanStep(
            step_type="configure_qa",
            description="Configure QA checkpointer with appropriate settings",
            qa_config=qa_config,
            dependencies=["select_runbook"],
            parameters={
                "qa_mode": qa_config.qa_mode,
                "enable_contract_lint": qa_config.enable_contract_lint,
                "enable_schema_validation": qa_config.enable_schema_validation,
                "enable_integrity_checks": qa_config.enable_integrity_checks,
                "enable_replay_testing": qa_config.enable_replay_testing,
            },
        ))

        # Step 3: Prepare inputs based on required inputs
        prepare_step = RouterPlanStep(
            step_type="prepare_inputs",
            description="Prepare runbook inputs from available data",
            dependencies=["select_runbook"],
            parameters={
                "required_inputs": selected_runbook.required_inputs,
                "available_bundle": bundle_reference,
                "tool_diffs_provided": tool_diffs is not None,
            },
        )
        steps.append(prepare_step)

        # Step 4: Run QA
        steps.append(RouterPlanStep(
            step_type="run_qa",
            description="Execute QA validation with configured checkpointer",
            qa_config=qa_config,
            dependencies=["configure_qa", "prepare_inputs"],
            parameters={
                "checkpoints_enabled": qa_config.checkpoints_enabled,
                "timeout_seconds": qa_config.timeout_seconds,
            },
        ))

        # Step 5: Analyze QA results
        steps.append(RouterPlanStep(
            step_type="analyze_results",
            description="Analyze QA results and generate findings report",
            dependencies=["run_qa"],
            parameters={},
        ))

        # Step 6: Produce reproduction and report
        steps.append(RouterPlanStep(
            step_type="produce_reproduction_and_report",
            description="Generate reproduction bundle and final diagnostic report",
            dependencies=["analyze_results"],
            parameters={
                "output_formats": ["json", "markdown"],
                "include_recommendations": True,
            },
        ))

        return steps

    def _estimate_total_duration(self, runbook: RunbookMetadata, analysis: Dict[str, Any]) -> int:
        """Estimate total duration in minutes."""
        base = runbook.estimated_duration_minutes

        # Adjust for complexity
        complexity = analysis.get("complexity_score", 0)
        if complexity > 0.7:
            base = int(base * 1.5)

        # Adjust for strictness
        if self.strictness == StrictnessLevel.THOROUGH:
            base = int(base * 1.3)
        elif self.strictness == StrictnessLevel.FAST:
            base = int(base * 0.7)

        return max(1, base)

    def _generate_warnings(
        self,
        runbook: RunbookMetadata,
        runbook_metadata: Dict[str, Any],
        analysis: Dict[str, Any],
    ) -> List[str]:
        """Generate warnings about potential issues."""
        warnings: List[str] = []

        # Use metadata-tracked missing inputs (only for selected runbook)
        missing_inputs = runbook_metadata.get("missing_inputs", set())
        if missing_inputs:
            warnings.append(
                f"Missing required inputs: {', '.join(sorted(missing_inputs))}. "
                f"Runbook accuracy may be reduced."
            )

        if analysis.get("complexity_score", 0) > 0.7:
            warnings.append(
                "High complexity failure detected. Consider manual review alongside automated checks."
            )

        if self.strictness == StrictnessLevel.FAST and runbook.estimated_duration_minutes > 30:
            warnings.append(
                f"Fast mode selected but runbook takes {runbook.estimated_duration_minutes} minutes. "
                f"Consider 'balanced' or 'thorough' for comprehensive analysis."
            )

        return warnings

    def _create_no_candidates_plan(
        self,
        plan_id: str,
        analysis: Dict[str, Any],
        available_inputs: Set[str],
    ) -> RouterPlan:
        """Create a plan when no suitable runbooks are found."""
        # Use generic integration diagnostics runbook if available
        generic_id = "integration_diagnostics_generic"
        generic_runbook = RunbookMetadata(
            id=generic_id,
            name="Generic Integration Diagnostics",
            description="Fallback runbook for unclassified integration failures",
            applicable_failure_types=[FailureSignalType.UNKNOWN],
            required_inputs=["bundle_reference"],
            optional_inputs=list(available_inputs),
            produces_artifacts=["diagnostic_report", "recommendations"],
            strictness_levels=list(StrictnessLevel),
            estimated_duration_minutes=15,
            priority=5,
            tags=["fallback", "generic"],
        )

        qa_config = QAConfig(qa_mode="standard", enable_contract_lint=True)

        steps = [
            RouterPlanStep(
                step_type="select_runbook",
                description="Select generic fallback runbook",
                runbook_id=generic_id,
            ),
            RouterPlanStep(
                step_type="configure_qa",
                description="Configure basic QA validation",
                qa_config=qa_config,
                dependencies=["select_runbook"],
            ),
            RouterPlanStep(
                step_type="run_qa",
                description="Execute basic QA checks",
                qa_config=qa_config,
                dependencies=["configure_qa"],
            ),
            RouterPlanStep(
                step_type="produce_reproduction_and_report",
                description="Generate diagnostic report with recommendations",
                dependencies=["run_qa"],
            ),
        ]

        warnings = [
            "No specialized runbooks match the failure signals.",
            "Using generic fallback runbook.",
            f"Primary root cause: {analysis.get('likely_root_cause', 'unknown')}",
        ]

        return RouterPlan(
            plan_id=plan_id,
            selected_runbook=generic_runbook,
            qa_config=qa_config,
            steps=steps,
            reasoning=(
                "No specialized runbooks found. Using generic fallback. "
                f"Analysis: {analysis.get('signal_strength', 0):.1%} signal strength, "
                f"complexity: {analysis.get('complexity_score', 0):.2f}"
            ),
            confidence=0.3,
            estimated_total_duration_minutes=15,
            warnings=warnings,
        )


def load_failure_signals(path: str | Path) -> List[FailureSignal]:
    """Load failure signals from JSON file."""
    with open(path) as f:
        data = json.load(f)

    signals_data = data.get("signals", [])
    if isinstance(signals_data, dict):
        # Single signal format
        signals_data = [signals_data]

    return [FailureSignal.from_dict(s) for s in signals_data]


def load_runbook_catalog(path: str | Path) -> RunbookCatalog:
    """Load runbook catalog from JSON file."""
    catalog = RunbookCatalog()
    catalog.load_from_json(path)
    return catalog


def route_command(args) -> RouterPlan:
    """CLI: Route failure to runbook."""
    # Load failure signals
    signals = load_failure_signals(args.failure_signals)

    # Load catalog
    catalog = load_runbook_catalog(args.runbook_catalog)

    # Parse available inputs
    available_inputs = set()
    if args.available_inputs:
        available_inputs = set(args.available_inputs.split(","))

    # Create router
    strictness = StrictnessLevel(args.strictness)
    router = RunbookRouter(catalog=catalog, strictness=strictness)

    # Route
    bundle_ref = args.bundle_reference if hasattr(args, 'bundle_reference') else None
    tool_diffs = None
    if args.tool_diffs:
        with open(args.tool_diffs) as f:
            tool_diffs = json.load(f)

    plan = router.route(
        failure_signals=signals,
        bundle_reference=bundle_ref,
        tool_diffs=tool_diffs,
        available_inputs=available_inputs,
    )

    return plan


def list_runbooks_command(args) -> int:
    """CLI: List available runbooks."""
    catalog = RunbookCatalog()
    catalog.load_from_json(args.runbook_catalog)

    print("Available Runbooks:")
    print("=" * 60)

    for runbook in catalog._runbooks.values():
        print(f"\nID: {runbook.id}")
        print(f"Name: {runbook.name}")
        print(f"Description: {runbook.description}")
        print(f"Priority: {runbook.priority}")
        print(f"Est. Duration: {runbook.estimated_duration_minutes} minutes")
        print(f"Applicable Failures: {', '.join(ft.value for ft in runbook.applicable_failure_types)}")
        print(f"Required Inputs: {', '.join(runbook.required_inputs)}")
        print(f"Strictness Levels: {', '.join(sl.value for sl in runbook.strictness_levels)}")
        print(f"Tags: {', '.join(runbook.tags)}")

    return 0


def validate_signal_command(args) -> int:
    """CLI: Validate failure signal JSON."""
    with open(args.failure_signal) as f:
        data = json.load(f)

    errors: List[str] = []
    warnings: List[str] = []

    # Validate structure
    if "signals" not in data:
        errors.append("Missing 'signals' array")
    else:
        signals = data["signals"]
        if not isinstance(signals, list):
            errors.append("'signals' must be an array")

        for i, s in enumerate(signals):
            if "signal_type" not in s:
                errors.append(f"Signal {i}: missing 'signal_type'")
            elif s["signal_type"] not in [ft.value for ft in FailureSignalType]:
                warnings.append(f"Signal {i}: unknown signal_type '{s.get('signal_type')}'")

            if "confidence" not in s:
                warnings.append(f"Signal {i}: missing 'confidence', defaulting to 0.5")
            elif not 0 <= s.get("confidence", 0) <= 1:
                errors.append(f"Signal {i}: confidence must be 0-1")

    # Output results
    if errors:
        print("Validation FAILED")
        for e in errors:
            print(f"  ERROR: {e}")
    if warnings:
        print("Validation WARNINGS:")
        for w in warnings:
            print(f"  WARNING: {w}")

    valid = len(errors) == 0
    if valid:
        print("Validation PASSED")

    if args.json:
        output = {
            "valid": valid,
            "errors": errors,
            "warnings": warnings,
        }
        print(json.dumps(output, indent=2))

    return 0 if valid else 1


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Agent Integration Runbook Router",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Route a failure with a runbook catalog and bundle reference
  %(prog)s route --failure-signals signals.json --runbook-catalog catalog.json \\
      --bundle-reference ./bundles/run123 --strictness thorough

  # Route with available inputs specified
  %(prog)s route --failure-signals signals.json --runbook-catalog catalog.json \\
      --available-inputs tool_diff,ledger_export,prompt_snapshot

  # Route with tool diffs
  %(prog)s route --failure-signals signals.json --runbook-catalog catalog.json \\
      --tool-diffs ./diffs/tool_exec_diff.json --strictness fast

  # List available runbooks
  %(prog)s list-runbooks --runbook-catalog catalog.json

  # Validate failure signal JSON
  %(prog)s validate-signal signals.json
"""
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Route command
    route_parser = subparsers.add_parser("route", help="Route failure to runbook")
    route_parser.add_argument("--failure-signals", required=True,
                              help="Path to JSON file with failure signals")
    route_parser.add_argument("--runbook-catalog", required=True,
                              help="Path to runbook catalog JSON")
    route_parser.add_argument("--bundle-reference",
                              help="Reference to the run bundle (path or ID)")
    route_parser.add_argument("--tool-diffs",
                              help="Path to tool-call diff JSON output")
    route_parser.add_argument("--available-inputs",
                              help="Comma-separated list of available input types")
    route_parser.add_argument("--strictness", default="balanced",
                              choices=[sl.value for sl in StrictnessLevel],
                              help="Strictness level for runbook selection")
    route_parser.add_argument("--json", action="store_true",
                              help="Output plan as JSON")

    # List runbooks command
    list_parser = subparsers.add_parser("list-runbooks", help="List available runbooks")
    list_parser.add_argument("--runbook-catalog", required=True,
                             help="Path to runbook catalog JSON")

    # Validate signal command
    validate_parser = subparsers.add_parser("validate-signal",
                                            help="Validate failure signal JSON")
    validate_parser.add_argument("failure_signal",
                                 help="Path to failure signal JSON file")
    validate_parser.add_argument("--json", action="store_true",
                                 help="Output validation result as JSON")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    try:
        if args.command == "route":
            plan = route_command(args)
            if args.json:
                print(json.dumps(plan.to_dict(), indent=2))
            else:
                print("=" * 60)
                print("ROUTER PLAN")
                print("=" * 60)
                print(f"Plan ID: {plan.plan_id}")
                print(f"Selected Runbook: {plan.selected_runbook.name}")
                print(f"Confidence: {plan.confidence:.1%}")
                print(f"Estimated Duration: {plan.estimated_total_duration_minutes} minutes")
                print(f"\nReasoning: {plan.reasoning}")
                print("\n" + "=" * 60)
                print("EXECUTION STEPS:")
                print("=" * 60)
                for i, step in enumerate(plan.steps, 1):
                    print(f"\n{i}. {step.step_type.upper()}: {step.description}")
                    if step.qa_config:
                        print(f"   QA Mode: {step.qa_config.qa_mode}")
                    if step.parameters:
                        for k, v in step.parameters.items():
                            print(f"   {k}: {v}")
                if plan.warnings:
                    print("\n" + "=" * 60)
                    print("WARNINGS:")
                    for w in plan.warnings:
                        print(f"  - {w}")
                print()
            return 0

        elif args.command == "list-runbooks":
            return list_runbooks_command(args)

        elif args.command == "validate-signal":
            return validate_signal_command(args)

    except FileNotFoundError as e:
        print(f"Error: File not found - {e}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON - {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
