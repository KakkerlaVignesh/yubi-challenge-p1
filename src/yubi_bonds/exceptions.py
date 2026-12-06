"""Typed domain exceptions for the Yubi high-precision bond pricing engine."""


class YubiBondsError(Exception):
    """Base exception for all bond pricing engine errors."""


class InvalidBondError(YubiBondsError):
    """Raised when instrument terms, dates, or schedules are invalid."""


class InvalidConventionError(YubiBondsError):
    """Raised when an unsupported day-count, business-day, or compounding convention is given."""


class InvalidScheduleError(YubiBondsError):
    """Raised when coupon or amortization schedule generation fails or is inconsistent."""


class InvalidMarketDataError(YubiBondsError):
    """Raised when curve, calendar, or order-book market data is malformed or invalid."""


class NoSolutionError(YubiBondsError):
    """Raised when a numerical solver (YTM, XIRR, Z-spread) cannot bracket or converge."""


class DegenerateBookError(YubiBondsError):
    """Raised when an order book cannot support a requested elasticity or clearing calculation."""
