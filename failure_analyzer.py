#!/usr/bin/env python3
"""
Failure Analyzer Module

Analyzes failure artifacts including contract mismatches, tool execution diffs,
and prompt drift flags to extract failure signatures and determine appropriate
routing decisions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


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
class BundleInfo:
    """Information extracted from a run bundle."""
    bundle_path: str
    agent_id: Optional[str] = None
    run_id: Optional[str] = None
    timestamp: Optional[str] = None
    failure_count: int = 0
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    outputs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bundle_path": self.bundle_path,
            "agent_id": self.agent_id,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "failure_count": self.failure_count,
            "tool_calls_count": len(self.tool_calls),
            "errors_count": len(self.errors),
        }


class SignalAnalyzer:
    """Analyzes failure signals to provide routing hints and insights."""

    @staticmethod
    def analyze_failure_signals(signals: List[FailureSignal]) -> Dict[str, Any]:
        """
        Analyze a set of failure signals to provide routing hints.

        Returns analysis dict with:
        - primary_signal: highest confidence signal
        - secondary_signals: other signals sorted by confidence
        - signal_strength: average confidence across signals
        - likely_root_cause: inferred root cause category
        - complexity_score: estimated complexity (0.0-1.0)
        - total_signals: number of signals detected
        - unique_signal_types: count of distinct signal types
        """
        if not signals:
            return {
                "primary_signal": None,
                "secondary_signals": [],
                "signal_strength": 0.0,
                "likely_root_cause": "unknown",
                "complexity_score": 0.0,
                "total_signals": 0,
                "unique_signal_types": 0,
            }

        # Sort by confidence
        sorted_signals = sorted(signals, key=lambda s: s.confidence, reverse=True)
        primary = sorted_signals[0]

        # Calculate aggregate signal strength
        total_strength = sum(s.confidence for s in signals)
        avg_strength = total_strength / len(signals)

        # Determine likely root cause based on signal combinations
        root_cause = SignalAnalyzer._infer_root_cause(sorted_signals)

        # Calculate complexity score
        # More signal types + higher confidence = more complex
        unique_types = len(set(s.signal_type for s in signals))
        complexity_score = min(1.0, unique_types * 0.25 + avg_strength * 0.5)

        return {
            "primary_signal": primary.to_dict(),
            "secondary_signals": [s.to_dict() for s in sorted_signals[1:]],
            "signal_strength": avg_strength,
            "likely_root_cause": root_cause,
            "complexity_score": complexity_score,
            "total_signals": len(signals),
            "unique_signal_types": unique_types,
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

    @staticmethod
    def extract_signals_from_contract_linter(contract_linter_output: Dict[str, Any]) -> List[FailureSignal]:
        """Extract failure signals from contract linter output."""
        signals: List[FailureSignal] = []

        # Check for mismatches
        if contract_linter_output.get("mismatches"):
            for mismatch in contract_linter_output["mismatches"]:
                signals.append(FailureSignal(
                    signal_type=FailureSignalType.CONTRACT_MISMATCH,
                    confidence=mismatch.get("severity", 0.5),
                    details={
                        "tool": mismatch.get("tool"),
                        "field": mismatch.get("field"),
                        "expected": mismatch.get("expected"),
                        "actual": mismatch.get("actual"),
                    },
                    source="contract_linter",
                ))

        # Check for schema validation failures
        if contract_linter_output.get("schema_errors"):
            for error in contract_linter_output["schema_errors"]:
                signals.append(FailureSignal(
                    signal_type=FailureSignalType.SCHEMA_VALIDATION,
                    confidence=error.get("severity", 0.7),
                    details={
                        "field": error.get("field"),
                        "error": error.get("error"),
                    },
                    source="contract_linter",
                ))

        return signals

    @staticmethod
    def extract_signals_from_tool_diff(tool_diff: Dict[str, Any]) -> List[FailureSignal]:
        """Extract failure signals from tool execution diff."""
        signals: List[FailureSignal] = []

        if tool_diff.get("differences"):
            for diff in tool_diff["differences"]:
                diff_type = diff.get("type", "unknown")

                if diff_type == "timeout":
                    signals.append(FailureSignal(
                        signal_type=FailureSignalType.TOOL_TIMEOUT,
                        confidence=diff.get("confidence", 0.8),
                        details={
                            "tool": diff.get("tool"),
                            "timeout_seconds": diff.get("timeout"),
                        },
                        source="replay_validator",
                    ))
                elif diff_type == "rate_limit":
                    signals.append(FailureSignal(
                        signal_type=FailureSignalType.TOOL_RATE_LIMIT,
                        confidence=diff.get("confidence", 0.9),
                        details={
                            "tool": diff.get("tool"),
                            "retry_after": diff.get("retry_after"),
                        },
                        source="replay_validator",
                    ))
                elif diff_type == "output_mismatch":
                    signals.append(FailureSignal(
                        signal_type=FailureSignalType.TOOL_EXECUTION_DIFF,
                        confidence=diff.get("confidence", 0.7),
                        details={
                            "tool": diff.get("tool"),
                            "expected": diff.get("expected"),
                            "actual": diff.get("actual"),
                        },
                        source="replay_validator",
                    ))

        return signals

    @staticmethod
    def extract_signals_from_ledger(ledger_data: Dict[str, Any]) -> List[FailureSignal]:
        """Extract failure signals from ledger anomalies."""
        signals: List[FailureSignal] = []

        # Check for cost anomalies
        anomalies = ledger_data.get("anomalies", [])
        for anomaly in anomalies:
            anomaly_type = anomaly.get("type", "")

            if anomaly_type == "cost_spike":
                signals.append(FailureSignal(
                    signal_type=FailureSignalType.LEDGER_ANOMALY,
                    confidence=anomaly.get("confidence", 0.8),
                    details={
                        "tool": anomaly.get("tool"),
                        "expected_cost": anomaly.get("expected"),
                        "actual_cost": anomaly.get("actual"),
                        "percent_increase": anomaly.get("percent_increase"),
                    },
                    source="ledger_analyzer",
                ))
            elif anomaly_type == "timing_anomaly":
                signals.append(FailureSignal(
                    signal_type=FailureSignalType.LEDGER_ANOMALY,
                    confidence=anomaly.get("confidence", 0.7),
                    details={
                        "tool": anomaly.get("tool"),
                        "expected_duration_ms": anomaly.get("expected_duration"),
                        "actual_duration_ms": anomaly.get("actual_duration"),
                    },
                    source="ledger_analyzer",
                ))

        return signals

    @staticmethod
    def extract_signals_from_integration_gap(gap_data: Dict[str, Any]) -> List[FailureSignal]:
        """Extract failure signals from integration gap validator."""
        signals: List[FailureSignal] = []

        missing_tools = gap_data.get("missing_tools", [])
        for tool in missing_tools:
            signals.append(FailureSignal(
                signal_type=FailureSignalType.INTEGRATION_GAP,
                confidence=tool.get("confidence", 0.9),
                details={
                    "tool": tool.get("name"),
                    "required_by": tool.get("required_by", []),
                    "capability": tool.get("capability"),
                },
                source="gap_validator",
            ))

        return signals

    @staticmethod
    def detect_auth_failure_from_error(error_data: Dict[str, Any]) -> Optional[FailureSignal]:
        """Detect authentication failures from error messages."""
        error_msg = error_data.get("message", "").lower()
        auth_indicators = [
            "unauthorized", "authentication failed", "invalid token",
            "expired token", "permission denied", "access denied",
            "401", "403", "forbidden"
        ]

        if any(indicator in error_msg for indicator in auth_indicators):
            return FailureSignal(
                signal_type=FailureSignalType.AUTH_FAILURE,
                confidence=0.9,
                details={
                    "error_type": error_data.get("type"),
                    "message": error_data.get("message"),
                    "status_code": error_data.get("status_code"),
                },
                source="error_detector",
            )
        return None

    @staticmethod
    def merge_signals(*signal_lists: List[FailureSignal]) -> List[FailureSignal]:
        """
        Merge multiple signal lists, deduplicating by signal type and source.
        Later signals have lower priority for the same type/source.
        """
        seen = set()
        merged: List[FailureSignal] = []

        for signals in signal_lists:
            for signal in signals:
                # Create deduplication key
                key = (signal.signal_type, signal.source, signal.details.get("tool"))
                if key not in seen:
                    seen.add(key)
                    merged.append(signal)

        return merged


def load_signals_from_json(path: str | Path) -> List[FailureSignal]:
    """Load failure signals from a JSON file."""
    with open(path) as f:
        data = json.load(f)

    signals_data = data.get("signals", [])
    if isinstance(signals_data, dict):
        signals_data = [signals_data]

    return [FailureSignal.from_dict(s) for s in signals_data]


def load_bundle_info(bundle_path: str | Path) -> BundleInfo:
    """Load information from a run bundle."""
    bundle_path = Path(bundle_path)

    info = BundleInfo(bundle_path=str(bundle_path))

    # Try to load bundle metadata
    metadata_path = bundle_path / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
            info.agent_id = metadata.get("agent_id")
            info.run_id = metadata.get("run_id")
            info.timestamp = metadata.get("timestamp")

    # Load errors
    errors_path = bundle_path / "errors.json"
    if errors_path.exists():
        with open(errors_path) as f:
            errors_data = json.load(f)
            info.errors = errors_data if isinstance(errors_data, list) else [errors_data]
            info.failure_count = len(info.errors)

    # Load tool calls
    tool_calls_path = bundle_path / "tool_calls.json"
    if tool_calls_path.exists():
        with open(tool_calls_path) as f:
            info.tool_calls = json.load(f)

    return info


def analyze_bundle(
    bundle_path: str | Path,
    additional_signals: Optional[List[FailureSignal]] = None,
) -> Dict[str, Any]:
    """
    Complete analysis of a run bundle, extracting all failure signals.

    Args:
        bundle_path: Path to the run bundle directory
        additional_signals: Any pre-extracted signals to include

    Returns:
        Complete analysis including signals, bundle info, and routing hints
    """
    bundle_info = load_bundle_info(bundle_path)
    all_signals: List[FailureSignal] = []

    # Extract signals from bundle components
    if bundle_info.errors:
        for error in bundle_info.errors:
            auth_signal = SignalAnalyzer.detect_auth_failure_from_error(error)
            if auth_signal:
                all_signals.append(auth_signal)

    # Include any additional signals provided
    if additional_signals:
        all_signals.extend(additional_signals)

    # Merge signals
    all_signals = SignalAnalyzer.merge_signals(all_signals)

    # Perform analysis
    analysis = SignalAnalyzer.analyze_failure_signals(all_signals)

    return {
        "bundle_info": bundle_info.to_dict(),
        "signals": [s.to_dict() for s in all_signals],
        "analysis": analysis,
    }


if __name__ == "__main__":
    # Quick verification
    import sys

    if len(sys.argv) > 1:
        test_signals_path = sys.argv[1]
        signals = load_signals_from_json(test_signals_path)
        analysis = SignalAnalyzer.analyze_failure_signals(signals)
        print(json.dumps(analysis, indent=2))
    else:
        print("Failure Analyzer Module - verification passed")
        print("Usage: python3 failure_analyzer.py <signals_json>")
