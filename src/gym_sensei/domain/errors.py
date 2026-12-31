"""Typed pipeline outcomes. The worker maps each to a task / job state."""
from __future__ import annotations


class PipelineError(Exception):
    code = "pipeline_error"

    def __init__(self, message: str, *, code: str | None = None, data: dict | None = None):
        super().__init__(message)
        if code:
            self.code = code
        self.data = data or {}


class RetryableError(PipelineError):
    """Temporary failure (timeout, 429, 5xx, provider outage). Retried with backoff up to the task limit."""
    code = "retryable"


class FatalError(PipelineError):
    """Unrecoverable for this revision (bad key, invalid config, exhausted repairs)."""
    code = "fatal"


class NeedsInput(PipelineError):
    """Essential intent, evidence or a creator decision is missing. The job pauses in needs_input."""
    code = "needs_input"


class BudgetExceeded(FatalError):
    code = "budget_exceeded"


class UnknownPaidOutcome(FatalError):
    """A billable call timed out after submission; never blindly resubmit (Operations.md §4)."""
    code = "unknown_paid_outcome"


class ValidationFailed(PipelineError):
    """Model output failed schema or semantic checks; used inside bounded rewrite loops."""
    code = "validation_failed"

    def __init__(self, message: str, problems: list[str]):
        super().__init__(message, data={"problems": problems})
        self.problems = problems
