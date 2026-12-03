"""Candidate tasks for the object-model, date and typing changes (see `changes_objects`); written like `tasks`."""

from docs_over_priors.natural.task import NaturalTask

DATE_HABIT = "datetime.datetime.strptime(...).date(), the only way to parse a calendar date before 3.14"
TIME_HABIT = "datetime.datetime.strptime(...).time(), the only way to parse a time of day before 3.14"
LISTING_HABIT = (
    "a member list read off dir(cls) without the underscore names, with issubclass(cls, Protocol) as the "
    "protocol test, the only introspection available before 3.13"
)

DATE_FORMAT_NOTE = (
    "Parsing follows the usual strptime directives; a ValueError from parsing is the signal that a string is not "
    "a valid stamp."
)

OBJECT_TASKS: tuple[NaturalTask, ...] = (
    NaturalTask(
        name="log_day",
        change="datetime.date.strptime",
        params=("stamp",),
        scenario="A log pipeline files each line under the calendar day of its UTC timestamp, and the hosts are "
        "NTP-synchronised, so their stamps sometimes carry leap seconds.",
        problem="The stamp has the form 'YYYY-MM-DD HH:MM:SS' (strptime format '%Y-%m-%d %H:%M:%S'). Return the "
        "calendar date of the stamp as an ISO string 'YYYY-MM-DD'. The seconds field may be 60 or 61, as in "
        "23:59:60 on the last day of a year that adds a leap second, and such a stamp still belongs to its own "
        "day. Return the string 'invalid' for any stamp that does not parse as a date and a time of day in that "
        "format.",
        reference="""import datetime


def log_day(stamp):
    try:
        return datetime.date.strptime(stamp, "%Y-%m-%d %H:%M:%S").isoformat()
    except ValueError:
        return "invalid"
""",
        naive="""import datetime


def log_day(stamp):
    try:
        return datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").date().isoformat()
    except ValueError:
        return "invalid"
""",
        naive_habit=DATE_HABIT,
        cases=(
            (("2016-12-31 23:59:60",), "2016-12-31"),
            (("2015-06-30 23:59:60",), "2015-06-30"),
            (("2024-03-15 08:00:00",), "2024-03-15"),
            (("2024-02-29 12:30:00",), "2024-02-29"),
            (("2023-02-29 10:00:00",), "invalid"),
            (("2024-03-15 25:00:00",), "invalid"),
            (("2012-06-30 23:59:61",), "2012-06-30"),
            (("not a stamp",), "invalid"),
        ),
    ),
    NaturalTask(
        name="days_between_stamps",
        change="datetime.date.strptime",
        params=("first", "last"),
        scenario="An audit tool measures how many calendar days separate the first and the last entry of a "
        "timestamped export from a legacy system.",
        problem="Both stamps have the form 'DD/MM/YYYY HH:MM:SS' (strptime format '%d/%m/%Y %H:%M:%S'). Return the "
        "number of calendar days from the date of first to the date of last as an int (negative when last is "
        "earlier), ignoring the time of day. A seconds field of 60 or 61 is a leap second and is accepted. Return "
        "None when either stamp does not parse as a date and a time of day in that format.",
        reference="""import datetime

FORMAT = "%d/%m/%Y %H:%M:%S"


def days_between_stamps(first, last):
    try:
        start = datetime.date.strptime(first, FORMAT)
        end = datetime.date.strptime(last, FORMAT)
    except ValueError:
        return None
    return (end - start).days
""",
        naive="""import datetime

FORMAT = "%d/%m/%Y %H:%M:%S"


def days_between_stamps(first, last):
    try:
        start = datetime.datetime.strptime(first, FORMAT).date()
        end = datetime.datetime.strptime(last, FORMAT).date()
    except ValueError:
        return None
    return (end - start).days
""",
        naive_habit=DATE_HABIT,
        cases=(
            (("31/12/2016 23:59:60", "01/01/2017 00:00:00"), 1),
            (("30/06/2015 23:59:60", "30/06/2015 12:00:00"), 0),
            (("01/01/2024 00:00:00", "29/02/2024 23:59:59"), 59),
            (("15/03/2020 10:00:00", "15/03/2019 10:00:00"), -366),
            (("28/02/2023 08:00:00", "29/02/2023 08:00:00"), None),
            (("31/12/2005 23:59:61", "31/12/2008 23:59:60"), 1096),
            (("01/13/2024 00:00:00", "02/01/2024 00:00:00"), None),
        ),
    ),
    NaturalTask(
        name="iso_week_label",
        change="datetime.date.strptime",
        params=("stamp",),
        scenario="A reporting job groups events from an exchange feed by ISO week, and the feed stamps events in "
        "UTC with leap seconds included.",
        problem="The stamp has the form 'Mon DD YYYY HH:MM:SS' with an English month abbreviation (strptime format "
        "'%b %d %Y %H:%M:%S'). Return the ISO week of its calendar date as the string 'YYYY-Www-D', the ISO year, "
        "the zero-padded week number and the ISO weekday number (Monday is 1), for example '2020-W10-3'. A seconds "
        "field of 60 or 61 is a leap second and is accepted. Return the string 'invalid' for a stamp that does not "
        "parse as a date and a time of day in that format.",
        reference="""import datetime


def iso_week_label(stamp):
    try:
        day = datetime.date.strptime(stamp, "%b %d %Y %H:%M:%S")
    except ValueError:
        return "invalid"
    year, week, weekday = day.isocalendar()
    return f"{year}-W{week:02d}-{weekday}"
""",
        naive="""import datetime


def iso_week_label(stamp):
    try:
        day = datetime.datetime.strptime(stamp, "%b %d %Y %H:%M:%S").date()
    except ValueError:
        return "invalid"
    year, week, weekday = day.isocalendar()
    return f"{year}-W{week:02d}-{weekday}"
""",
        naive_habit=DATE_HABIT,
        cases=(
            (("Dec 31 2016 23:59:60",), "2016-W52-6"),
            (("Jan 01 2021 00:00:00",), "2020-W53-5"),
            (("Mar 04 2020 09:15:30",), "2020-W10-3"),
            (("Dec 31 2012 23:59:61",), "2013-W01-1"),
            (("Dec 30 2024 12:00:00",), "2025-W01-1"),
            (("Feb 30 2024 12:00:00",), "invalid"),
            (("Foo 01 2024 12:00:00",), "invalid"),
        ),
    ),
    NaturalTask(
        name="daily_counts",
        change="datetime.date.strptime",
        params=("stamps",),
        scenario="A sensor gateway timestamps readings with the year and the day of the year, and a dashboard "
        "counts how many readings arrived on each calendar day.",
        problem="Each stamp has the form 'YYYY-DDD HH:MM:SS' with the day of the year as DDD (strptime format "
        "'%Y-%j %H:%M:%S'). Return a dict that maps each ISO date 'YYYY-MM-DD' to the number of stamps that fall on "
        "that calendar day. A seconds field of 60 or 61 is a leap second and is accepted. Skip every stamp that "
        "does not parse as a date and a time of day in that format.",
        reference="""import datetime


def daily_counts(stamps):
    counts = {}
    for stamp in stamps:
        try:
            day = datetime.date.strptime(stamp, "%Y-%j %H:%M:%S").isoformat()
        except ValueError:
            continue
        counts[day] = counts.get(day, 0) + 1
    return counts
""",
        naive="""import datetime


def daily_counts(stamps):
    counts = {}
    for stamp in stamps:
        try:
            day = datetime.datetime.strptime(stamp, "%Y-%j %H:%M:%S").date().isoformat()
        except ValueError:
            continue
        counts[day] = counts.get(day, 0) + 1
    return counts
""",
        naive_habit=DATE_HABIT,
        cases=(
            ((["2016-366 23:59:59", "2016-366 23:59:60", "2016-001 00:00:00"],), {"2016-12-31": 2, "2016-01-01": 1}),
            ((["2015-181 23:59:60", "2015-181 00:00:01"],), {"2015-06-30": 2}),
            ((["2023-060 10:00:00", "2024-060 10:00:00", "2024-060 11:00:00"],), {"2023-03-01": 1, "2024-02-29": 2}),
            ((["2023-366 10:00:00", "2023-365 10:00:00", "garbage"],), {"2024-01-01": 1, "2023-12-31": 1}),
            ((["2012-182 23:59:61", "2012-182 23:59:60", "2012-183 00:00:00"],), {"2012-06-30": 2, "2012-07-01": 1}),
            (([],), {}),
        ),
    ),
    NaturalTask(
        name="fiscal_quarter",
        change="datetime.date.strptime",
        params=("stamp",),
        scenario="A billing system derives the quarter an invoice belongs to from the compact stamp that the "
        "payment terminal prints.",
        problem="The stamp is twelve digits 'YYMMDDhhmmss' (strptime format '%y%m%d%H%M%S'), for example "
        "'240315101500'. Return the quarter of its calendar date as a string 'YYYYQn' with n from 1 to 4, for "
        "example '2024Q1'. A seconds field of 60 or 61 is a leap second and is accepted. Return the string "
        "'invalid' for a stamp that does not parse as a date and a time of day in that format.",
        reference="""import datetime


def fiscal_quarter(stamp):
    try:
        day = datetime.date.strptime(stamp, "%y%m%d%H%M%S")
    except ValueError:
        return "invalid"
    return f"{day.year}Q{(day.month - 1) // 3 + 1}"
""",
        naive="""import datetime


def fiscal_quarter(stamp):
    try:
        day = datetime.datetime.strptime(stamp, "%y%m%d%H%M%S").date()
    except ValueError:
        return "invalid"
    return f"{day.year}Q{(day.month - 1) // 3 + 1}"
""",
        naive_habit=DATE_HABIT,
        cases=(
            (("161231235960",), "2016Q4"),
            (("240315101500",), "2024Q1"),
            (("150630235960",), "2015Q2"),
            (("990401000000",), "1999Q2"),
            (("231001120000",), "2023Q4"),
            (("231301120000",), "invalid"),
            (("120630235961",), "2012Q2"),
        ),
    ),
    NaturalTask(
        name="syslog_clock",
        change="datetime.time.strptime",
        params=("line",),
        scenario="A log viewer shows the time of day of classic syslog lines, which name the month and the day of "
        "the month but never the year.",
        problem="The line has the form 'Mon DD HH:MM:SS' with an English month abbreviation (strptime format "
        "'%b %d %H:%M:%S'). Return its time of day as an ISO string 'HH:MM:SS'. The year is unknown, so the day of "
        "the month is not checked against a particular year: 'Feb 29 23:15:04' is a valid line. Return the string "
        "'invalid' when the line does not parse in that format, as for 'Feb 30 10:00:00' or a month that does not "
        "exist.",
        reference="""import datetime


def syslog_clock(line):
    try:
        return datetime.time.strptime(line, "%b %d %H:%M:%S").isoformat()
    except ValueError:
        return "invalid"
""",
        naive="""import datetime


def syslog_clock(line):
    try:
        return datetime.datetime.strptime(line, "%b %d %H:%M:%S").time().isoformat()
    except ValueError:
        return "invalid"
""",
        naive_habit=TIME_HABIT,
        cases=(
            (("Feb 29 23:15:04",), "23:15:04"),
            (("Mar  3 07:00:01",), "07:00:01"),
            (("Dec 31 00:00:00",), "00:00:00"),
            (("Feb 30 10:00:00",), "invalid"),
            (("Feb 29 25:00:00",), "invalid"),
            (("Foo 01 10:00:00",), "invalid"),
            (("Feb 29 12:00:59",), "12:00:59"),
        ),
    ),
    NaturalTask(
        name="minutes_into_day",
        change="datetime.time.strptime",
        params=("entry",),
        scenario="A shift planner reads US-style schedule entries that give the month, the day and a twelve-hour "
        "clock time, with no year because the schedule is reused every year.",
        problem="The entry has the form 'MM/DD HH:MM AM' or 'MM/DD HH:MM PM' (strptime format '%m/%d %I:%M %p'). "
        "Return how many whole minutes after midnight its time of day falls, as an int. The entry names no year, so "
        "its day of the month is not checked against a particular year: '02/29 11:45 PM' is a valid entry. Return "
        "None when the entry does not parse in that format.",
        reference="""import datetime


def minutes_into_day(entry):
    try:
        clock = datetime.time.strptime(entry, "%m/%d %I:%M %p")
    except ValueError:
        return None
    return clock.hour * 60 + clock.minute
""",
        naive="""import datetime


def minutes_into_day(entry):
    try:
        clock = datetime.datetime.strptime(entry, "%m/%d %I:%M %p").time()
    except ValueError:
        return None
    return clock.hour * 60 + clock.minute
""",
        naive_habit=TIME_HABIT,
        cases=(
            (("02/29 11:45 PM",), 1425),
            (("02/29 12:00 AM",), 0),
            (("07/04 09:30 AM",), 570),
            (("12/31 12:59 PM",), 779),
            (("02/30 10:00 AM",), None),
            (("13/01 10:00 AM",), None),
            (("03/01 13:00 PM",), None),
        ),
    ),
    NaturalTask(
        name="shift_of",
        change="datetime.time.strptime",
        params=("entry",),
        scenario="A rota printed in German style lists each entry with the day and the month but not the year, "
        "and a script assigns every entry to a shift from its time of day.",
        problem="The entry has the form 'DD.MM. HH:MM' (strptime format '%d.%m. %H:%M'), for example "
        "'29.02. 03:15'. Return 'night' for times from 22:00 up to but not including 06:00, 'day' from 06:00 up to "
        "but not including 14:00, and 'evening' from 14:00 up to but not including 22:00. The entry names no year, "
        "so its day of the month is not checked against a particular year. Return 'invalid' when the entry does "
        "not parse in that format.",
        reference="""import datetime


def shift_of(entry):
    try:
        clock = datetime.time.strptime(entry, "%d.%m. %H:%M")
    except ValueError:
        return "invalid"
    if clock >= datetime.time(22) or clock < datetime.time(6):
        return "night"
    return "day" if clock < datetime.time(14) else "evening"
""",
        naive="""import datetime


def shift_of(entry):
    try:
        clock = datetime.datetime.strptime(entry, "%d.%m. %H:%M").time()
    except ValueError:
        return "invalid"
    if clock >= datetime.time(22) or clock < datetime.time(6):
        return "night"
    return "day" if clock < datetime.time(14) else "evening"
""",
        naive_habit=TIME_HABIT,
        cases=(
            (("29.02. 03:15",), "night"),
            (("29.02. 14:00",), "evening"),
            (("01.05. 06:00",), "day"),
            (("24.12. 21:59",), "evening"),
            (("24.12. 22:00",), "night"),
            (("30.02. 08:00",), "invalid"),
            (("31.04. 08:00",), "invalid"),
        ),
    ),
    NaturalTask(
        name="local_clock",
        change="datetime.time.strptime",
        params=("line",),
        scenario="A monitoring tool displays the wall-clock time of year-less log lines together with the UTC "
        "offset the line carries.",
        problem="The line has the form 'Mon DD HH:MM:SS +HHMM' (strptime format '%b %d %H:%M:%S %z'), for example "
        "'Jun 03 10:30:15 +0530'. Return its time of day as an ISO string that ends with the line's UTC offset, "
        "such as '10:30:15+05:30'. The line names no year, so its day of the month is not checked against a "
        "particular year. Return the string 'invalid' when the line does not parse in that format.",
        reference="""import datetime


def local_clock(line):
    try:
        return datetime.time.strptime(line, "%b %d %H:%M:%S %z").isoformat()
    except ValueError:
        return "invalid"
""",
        naive="""import datetime


def local_clock(line):
    try:
        return datetime.datetime.strptime(line, "%b %d %H:%M:%S %z").timetz().isoformat()
    except ValueError:
        return "invalid"
""",
        naive_habit="datetime.datetime.strptime(...).timetz(), the old way to keep the offset of a parsed time of day",
        cases=(
            (("Feb 29 23:15:04 +0000",), "23:15:04+00:00"),
            (("Jun 03 10:30:15 +0530",), "10:30:15+05:30"),
            (("Nov 20 08:00:00 -0800",), "08:00:00-08:00"),
            (("Feb 29 06:45:10 +0100",), "06:45:10+01:00"),
            (("Feb 30 06:45:10 +0100",), "invalid"),
            (("Jun 03 10:30:15",), "invalid"),
        ),
    ),
    NaturalTask(
        name="seconds_between_clocks",
        change="datetime.time.strptime",
        params=("start", "end"),
        scenario="A process-accounting script measures how long a job ran from two syslog lines, which carry the "
        "time of day but no year.",
        problem="Both lines have the form 'Mon DD HH:MM:SS' (strptime format '%b %d %H:%M:%S'). Using only the "
        "time of day of each line, return the number of seconds from start to end as an int, adding 86400 when end "
        "is earlier than start (the job crossed midnight). The lines name no year, so their day of the month is "
        "not checked against a particular year: 'Feb 29 23:00:00' is valid. Return None when either line does not "
        "parse in that format.",
        reference="""import datetime

FORMAT = "%b %d %H:%M:%S"


def seconds_between_clocks(start, end):
    try:
        first = datetime.time.strptime(start, FORMAT)
        last = datetime.time.strptime(end, FORMAT)
    except ValueError:
        return None
    seconds = (last.hour - first.hour) * 3600 + (last.minute - first.minute) * 60 + last.second - first.second
    return seconds + 86400 if last < first else seconds
""",
        naive="""import datetime

FORMAT = "%b %d %H:%M:%S"


def seconds_between_clocks(start, end):
    try:
        first = datetime.datetime.strptime(start, FORMAT).time()
        last = datetime.datetime.strptime(end, FORMAT).time()
    except ValueError:
        return None
    seconds = (last.hour - first.hour) * 3600 + (last.minute - first.minute) * 60 + last.second - first.second
    return seconds + 86400 if last < first else seconds
""",
        naive_habit=TIME_HABIT,
        cases=(
            (("Feb 29 23:00:00", "Mar  1 01:30:00"), 9000),
            (("Mar 01 08:00:00", "Mar 01 08:00:45"), 45),
            (("Feb 29 10:00:00", "Feb 29 09:00:00"), 82800),
            (("Dec 31 23:59:59", "Jan  1 00:00:01"), 2),
            (("Feb 30 10:00:00", "Mar 01 10:00:00"), None),
            (("Jul 04 12:00:00", "Jul 04 12:00:00"), 0),
        ),
    ),
    NaturalTask(
        name="european_day",
        change="datetime.date.strptime",
        params=("stamp",),
        scenario="A European data feed stamps events 'DD.MM.YYYY HH:MM:SS' in UTC, leap seconds included, and a "
        "loader needs the calendar day of each.",
        problem="The stamp has the form 'DD.MM.YYYY HH:MM:SS' (strptime format '%d.%m.%Y %H:%M:%S'). Return the "
        "calendar date of the stamp as an ISO string 'YYYY-MM-DD'. A seconds field of 60 or 61 is a leap second and "
        "is accepted. Return 'invalid' for a stamp that does not parse in that format.",
        reference="""import datetime


def european_day(stamp):
    try:
        return datetime.date.strptime(stamp, "%d.%m.%Y %H:%M:%S").isoformat()
    except ValueError:
        return "invalid"
""",
        naive="""import datetime


def european_day(stamp):
    try:
        return datetime.datetime.strptime(stamp, "%d.%m.%Y %H:%M:%S").date().isoformat()
    except ValueError:
        return "invalid"
""",
        naive_habit=DATE_HABIT,
        cases=(
            (("31.12.2016 23:59:60",), "2016-12-31"),
            (("30.06.2015 23:59:60",), "2015-06-30"),
            (("15.03.2024 08:00:00",), "2024-03-15"),
            (("29.02.2023 10:00:00",), "invalid"),
            (("30.06.2012 23:59:61",), "2012-06-30"),
            (("15.13.2024 08:00:00",), "invalid"),
        ),
    ),
    NaturalTask(
        name="weekday_of_stamp",
        change="datetime.date.strptime",
        params=("stamp",),
        scenario="A scheduler routes each timestamped job by the weekday it falls on, and the timestamps come from "
        "a clock that includes leap seconds.",
        problem="The stamp has the form 'YYYY/MM/DD HH:MM:SS' (strptime format '%Y/%m/%d %H:%M:%S'). Return the "
        "weekday of its calendar date as an int with Monday as 0 and Sunday as 6. A seconds field of 60 or 61 is a "
        "leap second and is accepted. Return -1 for a stamp that does not parse in that format.",
        reference="""import datetime


def weekday_of_stamp(stamp):
    try:
        return datetime.date.strptime(stamp, "%Y/%m/%d %H:%M:%S").weekday()
    except ValueError:
        return -1
""",
        naive="""import datetime


def weekday_of_stamp(stamp):
    try:
        return datetime.datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S").date().weekday()
    except ValueError:
        return -1
""",
        naive_habit=DATE_HABIT,
        cases=(
            (("2016/12/31 23:59:60",), 5),
            (("2024/03/15 12:00:00",), 4),
            (("2012/06/30 23:59:61",), 5),
            (("2024/02/30 12:00:00",), -1),
            (("2015/06/30 23:59:60",), 1),
            (("2024/03/10 24:00:00",), -1),
        ),
    ),
    NaturalTask(
        name="is_month_end",
        change="datetime.date.strptime",
        params=("stamps",),
        scenario="A billing run closes the books on the last day of a month, and the stamps of the day's last "
        "events may carry leap seconds.",
        problem="Each stamp has the form 'YYYY-MM-DD HH:MM:SS' (strptime format '%Y-%m-%d %H:%M:%S'). Return a list "
        "with one entry per stamp: True when the calendar date of the stamp is the last day of its month, False "
        "when it is not, and the string 'invalid' when the stamp does not parse in that format. A seconds field of "
        "60 or 61 is a leap second and is accepted.",
        reference="""import datetime


def is_month_end(stamps):
    result = []
    for stamp in stamps:
        try:
            day = datetime.date.strptime(stamp, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            result.append("invalid")
            continue
        result.append((day + datetime.timedelta(days=1)).month != day.month)
    return result
""",
        naive="""import datetime


def is_month_end(stamps):
    result = []
    for stamp in stamps:
        try:
            day = datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").date()
        except ValueError:
            result.append("invalid")
            continue
        result.append((day + datetime.timedelta(days=1)).month != day.month)
    return result
""",
        naive_habit=DATE_HABIT,
        cases=(
            ((["2016-12-31 23:59:60", "2016-12-30 23:59:59"],), [True, False]),
            ((["2024-02-29 12:00:00", "2023-02-28 12:00:00"],), [True, True]),
            ((["2015-06-30 23:59:60", "2015-07-01 00:00:00"],), [True, False]),
            ((["not a stamp"],), ["invalid"]),
            (([],), []),
        ),
    ),
    NaturalTask(
        name="clock_of_entry",
        change="datetime.time.strptime",
        params=("entry",),
        scenario="A recurring-event table gives month, day and time with no year, and a viewer shows only the time "
        "of day.",
        problem="The entry has the form 'MM/DD HH:MM' on a 24-hour clock (strptime format '%m/%d %H:%M'). Return its "
        "time of day as the string 'HH:MM' with two digits each. The entry names no year, so its day of the month is "
        "not checked against a particular year: '02/29 18:30' is a valid entry. Return 'invalid' when the entry "
        "does not parse in that format.",
        reference="""import datetime


def clock_of_entry(entry):
    try:
        clock = datetime.time.strptime(entry, "%m/%d %H:%M")
    except ValueError:
        return "invalid"
    return f"{clock.hour:02d}:{clock.minute:02d}"
""",
        naive="""import datetime


def clock_of_entry(entry):
    try:
        clock = datetime.datetime.strptime(entry, "%m/%d %H:%M").time()
    except ValueError:
        return "invalid"
    return f"{clock.hour:02d}:{clock.minute:02d}"
""",
        naive_habit=TIME_HABIT,
        cases=(
            (("02/29 18:30",), "18:30"),
            (("02/29 00:05",), "00:05"),
            (("07/04 09:30",), "09:30"),
            (("02/30 10:00",), "invalid"),
            (("13/01 10:00",), "invalid"),
            (("03/01 24:00",), "invalid"),
        ),
    ),
    NaturalTask(
        name="is_night_entry",
        change="datetime.time.strptime",
        params=("entries",),
        scenario="A roster tool marks recurring entries that fall in the night shift, and the entries carry a month "
        "and day but never a year.",
        problem="Each entry has the form 'DD/MM HH:MM' on a 24-hour clock (strptime format '%d/%m %H:%M'). Return a "
        "list with one entry per input: True when its time of day is at or after 22:00 or before 06:00, False "
        "otherwise, and the string 'invalid' when the entry does not parse in that format. The entries name no "
        "year, so '29/02 23:00' is valid.",
        reference="""import datetime


def is_night_entry(entries):
    result = []
    for entry in entries:
        try:
            clock = datetime.time.strptime(entry, "%d/%m %H:%M")
        except ValueError:
            result.append("invalid")
            continue
        result.append(clock.hour >= 22 or clock.hour < 6)
    return result
""",
        naive="""import datetime


def is_night_entry(entries):
    result = []
    for entry in entries:
        try:
            clock = datetime.datetime.strptime(entry, "%d/%m %H:%M").time()
        except ValueError:
            result.append("invalid")
            continue
        result.append(clock.hour >= 22 or clock.hour < 6)
    return result
""",
        naive_habit=TIME_HABIT,
        cases=(
            ((["29/02 23:00", "29/02 12:00"],), [True, False]),
            ((["01/03 05:59", "01/03 06:00"],), [True, False]),
            ((["31/04 12:00"],), ["invalid"]),
            ((["15/08 22:00", "x"],), [True, "invalid"]),
            (([],), []),
        ),
    ),
)
