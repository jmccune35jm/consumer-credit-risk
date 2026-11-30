"""Data acquisition and structural validation.

Paths can be resolved, a delimited table can be checked, and the UCI
credit-card workbook can be read. No table has been cleaned or imputed.
"""

from credit_risk.data.ingestion import resolve_raw_dataset

SCHEDULED_PHASE = "Dataset acquisition and validation"
IMPLEMENTATION_STATUS = "structural_validation_only"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE", "resolve_raw_dataset"]
