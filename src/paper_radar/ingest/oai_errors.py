"""Errors raised while harvesting arXiv OAI-PMH."""


class OaiError(RuntimeError):
    """Any harvesting failure."""


class OaiForbiddenError(OaiError):
    """HTTP 403: stop at once, never retry."""


class OaiRetryExhaustedError(OaiError):
    """Still throttled or unreachable after the last backoff step."""


class OaiProtocolError(OaiError):
    """OAI-PMH error element other than noRecordsMatch, or unreadable XML."""
