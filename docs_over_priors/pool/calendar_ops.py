"""Pool functions built on datetime and calendar arithmetic, with ISO date strings as the interface."""

import random
from datetime import date, timedelta

from docs_over_priors.pool.samples import iso_date
from docs_over_priors.pool.spec import Param, PoolFunction


def _add_days_case(rng: random.Random) -> tuple[str, int]:
    return iso_date(rng), rng.randint(1, 400)


def _days_between_case(rng: random.Random) -> tuple[str, str]:
    start = iso_date(rng)
    return start, (date.fromisoformat(start) + timedelta(days=rng.randint(5, 300))).isoformat()


def _month_case(rng: random.Random) -> tuple[int, int]:
    return rng.randint(2000, 2030), rng.randint(1, 12)


CALENDAR_FUNCTIONS = (
    PoolFunction(
        name="add_days",
        library="datetime",
        summary="Move an ISO date forward by a number of days.",
        returns="ISO date string (YYYY-MM-DD)",
        params=(Param("iso_date", "date as YYYY-MM-DD"), Param("days", "number of days to add")),
        task="Return the ISO date (YYYY-MM-DD) that lies `days` days after `iso_date`.",
        aliases=("shift_date", "date_plus_days"),
        source="""
import datetime as _datetime


def add_days(iso_date, days):
    return (_datetime.date.fromisoformat(iso_date) + _datetime.timedelta(days=days)).isoformat()
""",
        case=_add_days_case,
    ),
    PoolFunction(
        name="days_between",
        library="datetime",
        summary="Number of days from one ISO date to another.",
        returns="int; negative when end is before start",
        params=(
            Param("start", "date as YYYY-MM-DD"),
            Param("end", "date as YYYY-MM-DD"),
            Param(
                "inclusive",
                "when true the end date is counted as well",
                default=False,
                flipped_default=True,
                default_behavior="The end date itself is not counted, so a date compared with itself gives 0.",
            ),
        ),
        task="Return the number of days from `start` to `end`, both ISO dates (YYYY-MM-DD).",
        aliases=("date_gap", "days_apart"),
        source="""
import datetime as _datetime


def days_between(start, end, inclusive=False):
    gap = _datetime.date.fromisoformat(end) - _datetime.date.fromisoformat(start)
    return gap.days + (1 if inclusive else 0)
""",
        case=_days_between_case,
    ),
    PoolFunction(
        name="weekday_name",
        library="datetime",
        summary="English weekday name of an ISO date.",
        returns="str, for example 'Monday'",
        params=(Param("iso_date", "date as YYYY-MM-DD"),),
        task="Return the English weekday name (for example Monday) of the ISO date `iso_date`.",
        aliases=("day_of_week", "weekday_label"),
        source="""
import datetime as _datetime

_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def weekday_name(iso_date):
    return _NAMES[_datetime.date.fromisoformat(iso_date).weekday()]
""",
        case=lambda rng: (iso_date(rng),),
    ),
    PoolFunction(
        name="last_day_of_month",
        library="calendar",
        summary="Number of the last day of a month.",
        returns="int",
        params=(Param("year", "four-digit year"), Param("month", "month number from 1 to 12")),
        task="Return the number of the last day of month `month` in year `year`.",
        aliases=("month_length", "final_day"),
        source="""
import calendar as _calendar


def last_day_of_month(year, month):
    return _calendar.monthrange(year, month)[1]
""",
        case=_month_case,
    ),
)
