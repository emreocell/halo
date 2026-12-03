"""Candidate tasks for the Fraction and Decimal changes (see `changes_numeric`); written like `tasks`."""

from docs_over_priors.natural.task import NaturalTask

FLOAT_FORMAT_HABIT = "format(n / d, spec): the true quotient is a float, rounded in binary before it is printed"
STRING_FORMAT_HABIT = (
    "format(str(fraction), spec): the string 'n/d' with the string rules of the mini-language, which allow no sign, "
    "no grouping and no alternate form"
)
STRICT_CONSTRUCTOR_HABIT = (
    "Fraction(value) / Decimal(value), the only constructors before 3.14, which also accept strings"
)

FRACTION_TASKS: tuple[NaturalTask, ...] = (
    NaturalTask(
        name="exact_digits",
        change="fractions.Fraction.float_format",
        params=("numerator", "denominator", "places"),
        scenario="A numerical-analysis notebook prints rational results to many digits to compare them with a "
        "high-precision reference.",
        problem="Return the exact quotient numerator / denominator as fixed-point text with `places` digits after "
        "the point, rounded half to even on the exact rational value (not on a binary float).",
        reference="""from fractions import Fraction


def exact_digits(numerator, denominator, places):
    return format(Fraction(numerator, denominator), f".{places}f")
""",
        naive="""def exact_digits(numerator, denominator, places):
    return format(numerator / denominator, f".{places}f")
""",
        naive_habit=FLOAT_FORMAT_HABIT,
        cases=(
            ((1, 3, 30), "0.333333333333333333333333333333"),
            ((2, 3, 25), "0.6666666666666666666666667"),
            ((1, 7, 40), "0.1428571428571428571428571428571428571429"),
            ((355, 113, 20), "3.14159292035398230088"),
            ((10000000000000000000000001, 3, 4), "3333333333333333333333333.6667"),
            ((1, 8, 2), "0.12"),
            ((5, 2, 0), "2"),
        ),
    ),
    NaturalTask(
        name="percent_share",
        change="fractions.Fraction.float_format",
        params=("part", "whole", "places"),
        scenario="A report generator shows each category's exact share of a total as a percentage.",
        problem="Return part / whole as a percentage with `places` digits after the point followed by a percent sign, "
        "computed from the exact ratio of the two integers and rounded half to even on that exact value.",
        reference="""from fractions import Fraction


def percent_share(part, whole, places):
    return format(Fraction(part, whole), f".{places}%")
""",
        naive="""def percent_share(part, whole, places):
    return format(part / whole, f".{places}%")
""",
        naive_habit=FLOAT_FORMAT_HABIT,
        cases=(
            ((1, 3, 20), "33.33333333333333333333%"),
            ((1, 8, 1), "12.5%"),
            ((1, 16, 2), "6.25%"),
            ((7, 40, 1), "17.5%"),
            ((1, 400, 1), "0.2%"),
            ((123456789, 1000000007, 15), "12.345678813580248%"),
        ),
    ),
    NaturalTask(
        name="scientific_label",
        change="fractions.Fraction.float_format",
        params=("numerator", "denominator", "digits"),
        scenario="A physics log prints very large and very small exact ratios in scientific notation.",
        problem="Return numerator / denominator in scientific notation with `digits` digits after the point of the "
        "coefficient (like the `e` presentation type), rounded on the exact rational value.",
        reference="""from fractions import Fraction


def scientific_label(numerator, denominator, digits):
    return format(Fraction(numerator, denominator), f".{digits}e")
""",
        naive="""def scientific_label(numerator, denominator, digits):
    return format(numerator / denominator, f".{digits}e")
""",
        naive_habit=FLOAT_FORMAT_HABIT,
        cases=(
            ((1000000000000000000000000000001, 3, 25), "3.3333333333333333333333333e+29"),
            ((1, 3, 30), "3.333333333333333333333333333333e-01"),
            ((7, 100000000000000000000, 12), "7.000000000000e-20"),
            ((22, 7, 20), "3.14285714285714285714e+00"),
            ((10000000000000000000000000000000000000000, 10000000001, 18), "9.999999999000000000e+29"),
            ((1, 2, 0), "5e-01"),
        ),
    ),
    NaturalTask(
        name="ledger_amount",
        change="fractions.Fraction.float_format",
        params=("cents", "divisor"),
        scenario="A ledger splits an amount held in integer cents evenly and prints each share in dollars.",
        problem="Return cents / (100 * divisor) dollars with exactly two digits after the point and a comma between "
        "thousands, rounded half to even on the exact rational value.",
        reference="""from fractions import Fraction


def ledger_amount(cents, divisor):
    return format(Fraction(cents, 100 * divisor), ",.2f")
""",
        naive="""def ledger_amount(cents, divisor):
    return format(cents / (100 * divisor), ",.2f")
""",
        naive_habit=FLOAT_FORMAT_HABIT,
        cases=(
            ((12345678901234567, 3), "41,152,263,004,115.22"),
            ((1000005, 1), "10,000.05"),
            ((25, 2), "0.12"),
            ((100000000000000000005, 7), "142,857,142,857,142,857.15"),
            ((999, 1), "9.99"),
            ((5, 4), "0.01"),
        ),
    ),
    NaturalTask(
        name="general_digits",
        change="fractions.Fraction.float_format",
        params=("numerator", "denominator", "significant"),
        scenario="A plotting tool labels exact tick values with a fixed number of significant digits.",
        problem="Return numerator / denominator with `significant` significant digits in the general format (like "
        "the `g` presentation type: fixed-point for moderate values, scientific notation otherwise), rounded on the "
        "exact rational value.",
        reference="""from fractions import Fraction


def general_digits(numerator, denominator, significant):
    return format(Fraction(numerator, denominator), f".{significant}g")
""",
        naive="""def general_digits(numerator, denominator, significant):
    return format(numerator / denominator, f".{significant}g")
""",
        naive_habit=FLOAT_FORMAT_HABIT,
        cases=(
            ((1, 3, 30), "0.333333333333333333333333333333"),
            ((10000000000000000000001, 3, 25), "3333333333333333333333.667"),
            ((1, 1000003, 12), "9.99997000009e-07"),
            ((123456789, 1000, 6), "123457"),
            ((1, 10000000, 3), "1e-07"),
            ((7, 2, 1), "4"),
        ),
    ),
    NaturalTask(
        name="render_ratio",
        change="fractions.Fraction.format_general",
        params=("numerator", "denominator", "spec"),
        scenario="A report template lets each column choose how a rational number is laid out, through a format "
        "specification string.",
        problem="Return the rational number numerator / denominator (in lowest terms, printed as 'n/d', or just 'n' "
        "for an integer) laid out by the standard format specification mini-language given in `spec`: fill, "
        "alignment, sign, the '#' flag that always shows the denominator, minimum width and a ',' or '_' separator "
        "that groups the digits of the numerator and the denominator. Return the string 'invalid' when `spec` is not "
        "a valid specification for this value.",
        reference="""from fractions import Fraction


def render_ratio(numerator, denominator, spec):
    try:
        return format(Fraction(numerator, denominator), spec)
    except (TypeError, ValueError):
        return "invalid"
""",
        naive="""from fractions import Fraction


def render_ratio(numerator, denominator, spec):
    try:
        return format(str(Fraction(numerator, denominator)), spec)
    except (TypeError, ValueError):
        return "invalid"
""",
        naive_habit=STRING_FORMAT_HABIT,
        cases=(
            ((7, 3, ">12"), "         7/3"),
            ((-7, 3, "*^15"), "*****-7/3******"),
            ((7, 3, "+"), "+7/3"),
            ((1234567, 89, ","), "1,234,567/89"),
            ((1234567, 8900, "_"), "1_234_567/8_900"),
            ((6, 3, "#"), "2/1"),
            ((6, 4, "=+10"), "+      3/2"),
            ((7, 3, "x"), "invalid"),
        ),
    ),
    NaturalTask(
        name="thousands_ratio",
        change="fractions.Fraction.format_general",
        params=("numerator", "denominator", "separator"),
        scenario="A dashboard prints large exact ratios so that their digits group in threes.",
        problem="Return numerator / denominator in lowest terms as 'n/d' (just 'n' when whole), with `separator` "
        "(',' or '_') between every three digits of the numerator and of the denominator, as the grouping option of "
        "the standard format specification mini-language does.",
        reference="""from fractions import Fraction


def thousands_ratio(numerator, denominator, separator):
    return format(Fraction(numerator, denominator), separator)
""",
        naive="""from fractions import Fraction


def thousands_ratio(numerator, denominator, separator):
    return str(Fraction(numerator, denominator))
""",
        naive_habit="str(fraction), which has no grouping, the only text form before 3.13",
        cases=(
            ((1234567, 8901, ","), "1,234,567/8,901"),
            ((1000000000000, 7, "_"), "1_000_000_000_000/7"),
            ((987654321, 1, ","), "987,654,321"),
            ((-1000000, 3, "_"), "-1_000_000/3"),
            ((12, 5, ","), "12/5"),
        ),
    ),
    NaturalTask(
        name="always_show_denominator",
        change="fractions.Fraction.format_general",
        params=("values",),
        scenario="An exact-arithmetic tool prints a list of ratios in one uniform 'n/d' style, even for whole values.",
        problem="`values` is a list of [numerator, denominator] pairs. Return one string: the pairs as exact ratios "
        "in lowest terms separated by ', ', each shown with its denominator even when it is 1 (so 4/2 shows as "
        "'2/1').",
        reference="""from fractions import Fraction


def always_show_denominator(values):
    return ", ".join(format(Fraction(n, d), "#") for n, d in values)
""",
        naive="""from fractions import Fraction


def always_show_denominator(values):
    return ", ".join(str(Fraction(n, d)) for n, d in values)
""",
        naive_habit="str(fraction), which drops a denominator of 1, the only text form before 3.13",
        cases=(
            (([[1, 3], [4, 2], [-6, 3]],), "1/3, 2/1, -2/1"),
            (([[5, 1]],), "5/1"),
            (([[0, 7], [3, 9]],), "0/1, 1/3"),
            (([[8, 4], [9, 6], [10, 5]],), "2/1, 3/2, 2/1"),
        ),
    ),
    NaturalTask(
        name="exact_ratio_of",
        change="fractions.Fraction.from_number",
        params=("value",),
        scenario="A data-import step turns numeric cells into exact ratios and must not guess at text cells.",
        problem="If `value` is a number (an int, a float or a bool), return its exact value as a tuple "
        "(numerator, denominator) in lowest terms. Return the string 'rejected' when it is anything else, such as "
        "text, None or a list.",
        reference="""from fractions import Fraction


def exact_ratio_of(value):
    try:
        ratio = Fraction.from_number(value)
    except TypeError:
        return "rejected"
    return (ratio.numerator, ratio.denominator)
""",
        naive="""from fractions import Fraction


def exact_ratio_of(value):
    try:
        ratio = Fraction(value)
    except (TypeError, ValueError):
        return "rejected"
    return (ratio.numerator, ratio.denominator)
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=(
            ((7,), (7, 1)),
            ((0.1,), (3602879701896397, 36028797018963968)),
            (("3/4",), "rejected"),
            (("0.25",), "rejected"),
            ((True,), (1, 1)),
            ((None,), "rejected"),
            (([1, 2],), "rejected"),
            (("abc",), "rejected"),
        ),
    ),
    NaturalTask(
        name="numeric_cells_total",
        change="fractions.Fraction.from_number",
        params=("cells",),
        scenario="A spreadsheet importer totals a column exactly but must leave out every cell that arrived as text.",
        problem="Return the exact sum of the cells that are numbers (ints and floats, taken at their exact value) as "
        "a tuple (numerator, denominator) in lowest terms, and ignore every cell that is text. Return (0, 1) when no "
        "cell is a number.",
        reference="""from fractions import Fraction


def numeric_cells_total(cells):
    total = Fraction(0)
    for cell in cells:
        try:
            total += Fraction.from_number(cell)
        except TypeError:
            continue
    return (total.numerator, total.denominator)
""",
        naive="""from fractions import Fraction


def numeric_cells_total(cells):
    total = Fraction(0)
    for cell in cells:
        try:
            total += Fraction(cell)
        except (TypeError, ValueError):
            continue
    return (total.numerator, total.denominator)
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=(
            (([1, "2", 0.5, "x", 3],), (9, 2)),
            ((["1/3", 2],), (2, 1)),
            ((["a", "b"],), (0, 1)),
            (([0.1, 0.2, 0.3],), (21617278211378381, 36028797018963968)),
            ((["10", "20"],), (0, 1)),
        ),
    ),
    NaturalTask(
        name="count_exact_numbers",
        change="fractions.Fraction.from_number",
        params=("items",),
        scenario="A validator counts how many entries of a mixed list are genuine numbers rather than numeric-looking "
        "text.",
        problem="Return how many entries of `items` can be converted to an exact ratio without parsing text: ints, "
        "floats and bools count; strings, None and lists never do.",
        reference="""from fractions import Fraction


def count_exact_numbers(items):
    count = 0
    for item in items:
        try:
            Fraction.from_number(item)
        except TypeError:
            continue
        count += 1
    return count
""",
        naive="""from fractions import Fraction


def count_exact_numbers(items):
    count = 0
    for item in items:
        try:
            Fraction(item)
        except (TypeError, ValueError):
            continue
        count += 1
    return count
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=(
            (([1, "1", 2.5, "2.5", None],), 2),
            ((["1/2", "3"],), 0),
            (([True, False, 0],), 3),
            (([],), 0),
            ((["x", [1], 4],), 1),
        ),
    ),
    NaturalTask(
        name="exact_decimal_of",
        change="decimal.Decimal.from_number",
        params=("value",),
        scenario="A pricing import converts numeric values to Decimal exactly and refuses anything that is text.",
        problem="If `value` is a number (an int, a float or a bool), return the exact Decimal of its value as the "
        "string str(decimal) gives, using the default context. Return the string 'rejected' for any other kind of "
        "value, text and lists included.",
        reference="""import decimal


def exact_decimal_of(value):
    try:
        return str(decimal.Decimal.from_number(value))
    except TypeError:
        return "rejected"
""",
        naive="""import decimal


def exact_decimal_of(value):
    try:
        return str(decimal.Decimal(value))
    except (TypeError, ValueError, decimal.InvalidOperation):
        return "rejected"
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=(
            ((0.1,), "0.1000000000000000055511151231257827021181583404541015625"),
            ((25,), "25"),
            (("1.50",), "rejected"),
            (("abc",), "rejected"),
            ((True,), "1"),
            ((None,), "rejected"),
            (([0, [1], 0],), "rejected"),
            ((1e-07,), "9.99999999999999954748111825886258685613938723690807819366455078125E-8"),
        ),
    ),
    NaturalTask(
        name="strict_decimal_total",
        change="decimal.Decimal.from_number",
        params=("cells",),
        scenario="A billing job adds up the numeric cells of a column and must skip cells that are text.",
        problem="Return the sum of the cells that are numbers (ints and floats, each taken at its exact value) as the "
        "string str(decimal) gives, adding in the default context, and ignore every cell that is text. Return '0' "
        "when no cell is a number.",
        reference="""import decimal


def strict_decimal_total(cells):
    total = decimal.Decimal(0)
    for cell in cells:
        try:
            total += decimal.Decimal.from_number(cell)
        except TypeError:
            continue
    return str(total)
""",
        naive="""import decimal


def strict_decimal_total(cells):
    total = decimal.Decimal(0)
    for cell in cells:
        try:
            total += decimal.Decimal(cell)
        except (TypeError, ValueError, decimal.InvalidOperation):
            continue
    return str(total)
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=(
            (([1, "2", 0.5, "x"],), "1.5"),
            ((["1.5", "2.5"],), "0"),
            (([0.1, 0.2],), "0.3000000000000000166533453694"),
            ((["a"],), "0"),
            (([100, "100", 0.001],), "100.0010000000000000000208167"),
        ),
    ),
    NaturalTask(
        name="signed_grouped",
        change="fractions.Fraction.format_general",
        params=("numerator", "denominator"),
        scenario="A balance sheet prints exact ratios with an explicit sign and grouped digits.",
        problem="Return numerator / denominator in lowest terms as 'n/d' (just 'n' when whole), always preceded by "
        "'+' or '-' and with a comma between every three digits of the numerator and of the denominator, as the sign "
        "and grouping options of the standard format specification mini-language give them.",
        reference="""from fractions import Fraction


def signed_grouped(numerator, denominator):
    return format(Fraction(numerator, denominator), "+,")
""",
        naive="""from fractions import Fraction


def signed_grouped(numerator, denominator):
    return format(str(Fraction(numerator, denominator)), "")
""",
        naive_habit="str(fraction), which has neither sign nor grouping, the only text form before 3.13",
        cases=(
            ((1234567, 8901), "+1,234,567/8,901"),
            ((-1000000, 3), "-1,000,000/3"),
            ((7, 3), "+7/3"),
            ((1000000000, 1), "+1,000,000,000"),
            ((0, 4), "+0"),
        ),
    ),
    NaturalTask(
        name="alternate_grouped",
        change="fractions.Fraction.format_general",
        params=("values",),
        scenario="A teaching tool lists exact ratios in a column, each shown with its denominator and grouped digits.",
        problem="`values` is a list of [numerator, denominator] pairs. Return the list of the ratios in lowest terms, "
        "each as text 'n/d' shown with its denominator even when it is 1, with an underscore between every three "
        "digits of both numbers, as the '#' flag and the '_' grouping option of the standard format specification "
        "mini-language give them.",
        reference="""from fractions import Fraction


def alternate_grouped(values):
    return [format(Fraction(n, d), "#_") for n, d in values]
""",
        naive="""from fractions import Fraction


def alternate_grouped(values):
    return [str(Fraction(n, d)) for n, d in values]
""",
        naive_habit="str(fraction), which drops a denominator of 1 and has no grouping, the only text form before 3.13",
        cases=(
            (([[1234567, 3], [1000000, 1]],), ["1_234_567/3", "1_000_000/1"]),
            (([[9, 4]],), ["9/4"]),
            (([[8, 2], [12345, 7]],), ["4/1", "12_345/7"]),
            (([],), []),
        ),
    ),
    NaturalTask(
        name="exact_mean_of_numbers",
        change="fractions.Fraction.from_number",
        params=("cells",),
        scenario="A statistics step averages the numeric cells of a column exactly and ignores cells that arrived "
        "as text.",
        problem="Return the exact mean of the cells that are numbers (ints and floats, taken at their exact value) as "
        "a tuple (numerator, denominator) in lowest terms, ignoring every cell that is text. Return the string "
        "'no numbers' when no cell is a number.",
        reference="""from fractions import Fraction


def exact_mean_of_numbers(cells):
    numbers = []
    for cell in cells:
        try:
            numbers.append(Fraction.from_number(cell))
        except TypeError:
            continue
    if not numbers:
        return "no numbers"
    mean = sum(numbers) / len(numbers)
    return (mean.numerator, mean.denominator)
""",
        naive="""from fractions import Fraction


def exact_mean_of_numbers(cells):
    numbers = []
    for cell in cells:
        try:
            numbers.append(Fraction(cell))
        except (TypeError, ValueError):
            continue
    if not numbers:
        return "no numbers"
    mean = sum(numbers) / len(numbers)
    return (mean.numerator, mean.denominator)
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=(
            (([1, "2", 4, "x"],), (5, 2)),
            ((["1/2", "3"],), "no numbers"),
            (([0.5, 0.25],), (3, 8)),
            (([1, 2, 4],), (7, 3)),
            ((["7"],), "no numbers"),
        ),
    ),
    NaturalTask(
        name="first_text_cell",
        change="decimal.Decimal.from_number",
        params=("cells",),
        scenario="A loader reports the position of the first cell that is not a real number, so the user can fix it.",
        problem="Return the index of the first cell of `cells` that is not a number (an int, a float or a bool): text "
        "that merely looks numeric counts as not a number. Return -1 when every cell is a number.",
        reference="""import decimal


def first_text_cell(cells):
    for index, cell in enumerate(cells):
        try:
            decimal.Decimal.from_number(cell)
        except TypeError:
            return index
    return -1
""",
        naive="""import decimal


def first_text_cell(cells):
    for index, cell in enumerate(cells):
        try:
            decimal.Decimal(cell)
        except (TypeError, ValueError, decimal.InvalidOperation):
            return index
    return -1
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=((([1, 2.5, "3", 4],), 2), (([1, 2, 3],), -1), ((["1.5"],), 0), (([0.1, "x", "1"],), 1), (([],), -1)),
    ),
    NaturalTask(
        name="exact_float_digits",
        change="decimal.Decimal.from_number",
        params=("values",),
        scenario="A debugging view shows the exact decimal expansion of the float readings and flags text entries.",
        problem="Return a list with one entry per element of `values`: for an int or a float the exact decimal "
        "expansion of its value as the text str(decimal) gives, otherwise the string 'text'.",
        reference="""import decimal


def exact_float_digits(values):
    result = []
    for value in values:
        try:
            result.append(str(decimal.Decimal.from_number(value)))
        except TypeError:
            result.append("text")
    return result
""",
        naive="""import decimal


def exact_float_digits(values):
    result = []
    for value in values:
        try:
            result.append(str(decimal.Decimal(value)))
        except (TypeError, ValueError, decimal.InvalidOperation):
            result.append("text")
    return result
""",
        naive_habit=STRICT_CONSTRUCTOR_HABIT,
        cases=(
            (([0.1, 2, "0.5"],), ["0.1000000000000000055511151231257827021181583404541015625", "2", "text"]),
            ((["abc", 1e-05],), ["text", "0.000010000000000000000818030539140313095458623138256371021270751953125"]),
            (([3.14, "3.14", 7],), ["3.140000000000000124344978758017532527446746826171875", "text", "7"]),
            (([],), []),
        ),
    ),
)
