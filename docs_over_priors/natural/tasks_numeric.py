"""Candidate tasks for the numeric and numeric-formatting changes (see `changes_numeric`); written like `tasks`."""

from docs_over_priors.natural.task import NaturalTask

SUMPROD_HABIT = (
    "a sum of pairwise products, each product rounded to a float before it is added (the documented "
    "sum(map(operator.mul, p, q, strict=True)))"
)

RANKED_HABIT = (
    "Pearson's coefficient of the raw values, the only method correlation() had, or of ranks in which tied values "
    "get distinct ranks"
)

NUMERIC_TASKS: tuple[NaturalTask, ...] = (
    NaturalTask(
        name="reconcile_ledger",
        change="math.sumprod",
        params=("amounts", "rates"),
        scenario="An accounting job checks that a set of lines nets out to zero, and the lines are large enough "
        "that rounding noise matters.",
        problem="Each line is an amount multiplied by a rate. Return the net of all the lines as a float, as if "
        "every product and every partial sum were carried at extended precision and only the final result were "
        "rounded.",
        reference="""import math


def reconcile_ledger(amounts, rates):
    return math.sumprod(amounts, rates)
""",
        naive="""def reconcile_ledger(amounts, rates):
    return sum(a * r for a, r in zip(amounts, rates))
""",
        naive_habit=SUMPROD_HABIT,
        cases=(
            (([7155570.32, 2964401.67, 1793086.12], [6.952, 6.101, -37.829381811]), -0.00017456186320079936),
            (([2421187.37, 6834413.76, 5203094.54], [7.126, 8.194, -14.079038346]), 0.0015367699027131572),
            (([100000000.0, 1.0, -100000000.0], [100000000.1, 0.5, 99999999.9]), 19999999.307907104),
            (([5143238.96, 3942004.0, 4804938.87], [3.156, 3.104, -5.924746047]), -0.00234914746737005),
            (([2, 3, 4], [10, 20, 30]), 200),
            (([], []), 0),
        ),
    ),
    NaturalTask(
        name="dot_or_mismatch",
        change="math.sumprod",
        params=("p", "q"),
        scenario="A signal-processing step correlates two recordings and must flag recordings of unequal length "
        "instead of guessing.",
        problem="Return the sum of the products of corresponding values of p and q, as if computed exactly and "
        "rounded once to a float, as the string float.hex() gives it. When p and q do not have the same length, "
        "return the string 'length mismatch'. Integer-only inputs give an int, returned as str().",
        reference="""import math


def dot_or_mismatch(p, q):
    try:
        total = math.sumprod(p, q)
    except ValueError:
        return "length mismatch"
    return total.hex() if isinstance(total, float) else str(total)
""",
        naive="""def dot_or_mismatch(p, q):
    try:
        total = sum(a * b for a, b in zip(p, q, strict=True))
    except ValueError:
        return "length mismatch"
    return total.hex() if isinstance(total, float) else str(total)
""",
        naive_habit=SUMPROD_HABIT,
        cases=(
            (
                ([-40.53, -47.15, -49.91, -36.51, 9.89, 27.63], [-46.876, -38.071, -33.23, -46.226, 21.886, 42.314]),
                "0x1.0755ed42c3c9fp+13",
            ),
            (
                ([43.54, -45.15, 49.97, 42.72, -14.95, -39.02], [-47.312, 14.122, -32.143, -47.056, 45.617, 33.817]),
                "-0x1.03dc08ce703b0p+13",
            ),
            (([1, 2, 3], [4, 5]), "length mismatch"),
            (([1, 2, 3], [4, 5, 6]), "32"),
            (([], []), "0"),
            (([0.5], [0.25, 8.0]), "length mismatch"),
            (
                ([45.68, 44.5, 29.49, 46.29, -36.81], [-23.393, -45.805, -46.228, -47.348, 47.206]),
                "-0x1.067c8fd9fd370p+13",
            ),
        ),
    ),
    NaturalTask(
        name="expanded_binomial_value",
        change="math.sumprod",
        params=("coefficients", "x"),
        scenario="A numerical-analysis demo evaluates an expanded polynomial near its root to show how much "
        "accuracy the monomial form throws away.",
        problem="The coefficients run from the constant term upward. Build the powers x**0, x**1, x**2, ... by "
        "repeated multiplication (1.0 first, each next power the previous one times x, each rounded to a float), "
        "then return the sum of coefficient times power as a float, as if exactly computed and rounded once. "
        "Return it as the string float.hex() gives.",
        reference="""import math


def expanded_binomial_value(coefficients, x):
    powers = []
    power = 1.0
    for _ in coefficients:
        powers.append(power)
        power *= x
    return math.sumprod(coefficients, powers).hex()
""",
        naive="""def expanded_binomial_value(coefficients, x):
    total = 0.0
    power = 1.0
    for c in coefficients:
        total += c * power
        power *= x
    return total.hex()
""",
        naive_habit=SUMPROD_HABIT,
        cases=(
            (([1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0], 1.0001), "0x1.0000000000000p-51"),
            (([-1.0, 5.0, -10.0, 10.0, -5.0, 1.0], 1.02), "0x1.b7cdfa0000000p-29"),
            (([1, -4, 6, -4, 1], 0.999), "0x1.1988000000000p-40"),
            (([-8, 12, -6, 1], 2.0000001), "0x1.0000000000000p-49"),
            (([5], 3.0), "0x1.4000000000000p+2"),
            (([1, -3, 3, -1], 0.9), "0x1.0624dd2f1aa00p-10"),
        ),
    ),
    NaturalTask(
        name="residual_vector",
        change="math.sumprod",
        params=("matrix", "solution", "rhs"),
        scenario="A linear-solver test measures how well a computed solution satisfies its system.",
        problem="For each row of the matrix return the residual rhs - (row . solution) as a float, where the dot "
        "product is computed as if exactly and rounded once to a float before it is subtracted from the "
        "right-hand side. Return each residual as the string float.hex() gives.",
        reference="""import math


def residual_vector(matrix, solution, rhs):
    return [(b - math.sumprod(row, solution)).hex() for row, b in zip(matrix, rhs)]
""",
        naive="""def residual_vector(matrix, solution, rhs):
    return [(b - sum(a * x for a, x in zip(row, solution))).hex() for row, b in zip(matrix, rhs)]
""",
        naive_habit=SUMPROD_HABIT,
        cases=(
            (([[0.1, 0.2], [0.3, 0.7]], [3.0, 0.7], [0.5, 1.4]), ["0x1.eb851eb851eb8p-5", "0x1.47ae147ae1480p-7"]),
            (
                ([[1.1, 2.2, 3.3], [4.4, 5.5, 6.6]], [0.9, -0.3, 0.2], [0.99, 1.7]),
                ["-0x1.0000000000000p-53", "-0x1.ee147ae147ae3p+0"],
            ),
            (([[1.0, 2.0], [3.0, 4.0]], [1.0, 1.0], [3.0, 7.0]), ["0x0.0p+0", "0x0.0p+0"]),
            (([[0.7, -0.1, 0.3]], [0.1, 0.7, 0.9], [0.27]), ["0x0.0p+0"]),
        ),
    ),
    NaturalTask(
        name="judge_agreement",
        change="statistics.correlation.ranked",
        params=("scores_a", "scores_b"),
        scenario="A contest organiser measures how closely two judges ordered the same entries; the scores are "
        "coarse and several entries share a score.",
        problem="Return the rank correlation coefficient (Spearman's) between the two judges' scores, one score "
        "per entry in the same order, as a float.",
        reference="""import statistics


def judge_agreement(scores_a, scores_b):
    return statistics.correlation(scores_a, scores_b, method="ranked")
""",
        naive="""import statistics


def judge_agreement(scores_a, scores_b):
    def ranks(values):
        ordered = sorted(values)
        return [ordered.index(v) + 1 for v in values]

    return statistics.correlation(ranks(scores_a), ranks(scores_b))
""",
        naive_habit=RANKED_HABIT,
        cases=(
            (([3, 1, 4, 4, 2, 5, 5], [2, 1, 5, 3, 3, 4, 5]), 0.8055555555555556),
            (([9, 9, 9, 7, 5, 5], [8, 9, 7, 7, 6, 4]), 0.8767140075192094),
            (([1, 2, 3, 4, 5], [5, 6, 7, 8, 11]), 1.0),
            (([10, 20, 20, 30, 40, 40, 40], [1, 3, 2, 2, 5, 4, 4]), 0.8860760232362956),
            (([4, 3, 2, 1], [1, 2, 2, 4]), -0.9486832980505138),
        ),
    ),
    NaturalTask(
        name="growth_direction",
        change="statistics.correlation.ranked",
        params=("x", "y"),
        scenario="A monitoring tool labels how a metric moves with time without assuming the movement is linear.",
        problem="Compute the rank correlation coefficient (Spearman's) of x and y, rounded to 9 decimal places. "
        "Return 'increasing' when it is 1.0, 'decreasing' when it is -1.0 and 'neither' otherwise.",
        reference="""import statistics


def growth_direction(x, y):
    rho = round(statistics.correlation(x, y, method="ranked"), 9)
    if rho == 1.0:
        return "increasing"
    if rho == -1.0:
        return "decreasing"
    return "neither"
""",
        naive="""import statistics


def growth_direction(x, y):
    rho = round(statistics.correlation(x, y), 9)
    if rho == 1.0:
        return "increasing"
    if rho == -1.0:
        return "decreasing"
    return "neither"
""",
        naive_habit=RANKED_HABIT,
        cases=(
            (([1, 2, 3, 4, 5, 6], [1, 4, 9, 16, 25, 36]), "increasing"),
            (([1, 2, 3, 4, 5], [100, 10, 1, 0.1, 0.01]), "decreasing"),
            (([1, 2, 3, 4, 5, 6], [2, 5, 3, 8, 9, 20]), "neither"),
            (([1, 2, 3, 4, 5], [1, 2, 2, 3, 4]), "neither"),
            (([1, 2, 3, 4], [10, 20, 30, 40]), "increasing"),
            (([1, 2, 3, 4, 5], [1, 1000, 1001, 1002, 1000000000]), "increasing"),
        ),
    ),
    NaturalTask(
        name="outlier_robust_trend",
        change="statistics.correlation.ranked",
        params=("hours", "load"),
        scenario="A capacity report asks how consistently server load rises with the hour of the shift, even "
        "when one reading is a freak spike.",
        problem="Return the rank correlation coefficient (Spearman's) between hours and load as a float.",
        reference="""import statistics


def outlier_robust_trend(hours, load):
    return statistics.correlation(hours, load, method="ranked")
""",
        naive="""import statistics


def outlier_robust_trend(hours, load):
    return statistics.correlation(hours, load)
""",
        naive_habit=RANKED_HABIT,
        cases=(
            (([1, 2, 3, 4, 5, 6, 7, 8], [10, 12, 13, 15, 400, 16, 18, 20]), 0.8571428571428571),
            (([1, 2, 3, 4, 5, 6], [5, 5, 6, 7, 7, 9]), 0.9710083124552245),
            (([8, 7, 6, 5, 4, 3], [2, 2, 3, 30, 31, 31]), -0.9710083124552245),
            (([1, 2, 3, 4, 5, 6, 7], [0.5, 0.4, 0.4, 0.9, 5.0, 5.0, 100.0]), 0.8728715609439694),
        ),
    ),
    NaturalTask(
        name="survey_association",
        change="statistics.correlation.ranked",
        params=("question_a", "question_b"),
        scenario="A survey team relates two five-point Likert questions answered by the same respondents.",
        problem="Return the rank correlation coefficient (Spearman's) between the answers to the two questions as "
        "a float. When either question has the same answer from every respondent the coefficient is undefined: "
        "return the string 'undefined' then.",
        reference="""import statistics


def survey_association(question_a, question_b):
    try:
        return statistics.correlation(question_a, question_b, method="ranked")
    except statistics.StatisticsError:
        return "undefined"
""",
        naive="""import statistics


def survey_association(question_a, question_b):
    def ranks(values):
        ordered = sorted(values)
        return [ordered.index(v) + 1 for v in values]

    try:
        return statistics.correlation(ranks(question_a), ranks(question_b))
    except statistics.StatisticsError:
        return "undefined"
""",
        naive_habit=RANKED_HABIT,
        cases=(
            (([5, 4, 4, 3, 3, 3, 2, 1, 1], [4, 5, 3, 3, 4, 2, 2, 2, 1]), 0.8114035087719298),
            (([3, 3, 3, 3], [1, 2, 3, 4]), "undefined"),
            (([1, 2, 3, 4, 5], [2, 2, 2, 2, 2]), "undefined"),
            (([2, 2, 4, 4, 5, 5, 1], [1, 1, 2, 3, 3, 5, 4]), 0.37384810272802954),
            (([1, 5], [2, 4]), 1.0),
            (([1, 1, 2, 2], [3, 4, 3, 4]), 0.0),
        ),
    ),
    NaturalTask(
        name="strongest_predictor",
        change="statistics.correlation.ranked",
        params=("target", "candidates"),
        scenario="A feature-screening script picks which candidate column tracks a target most closely, whatever "
        "the shape of the relationship.",
        problem="Return the index of the candidate column whose rank correlation coefficient (Spearman's) with "
        "the target has the largest absolute value; on an exact tie the lower index wins.",
        reference="""import statistics


def strongest_predictor(target, candidates):
    best = None
    best_strength = -1.0
    for index, column in enumerate(candidates):
        strength = abs(statistics.correlation(target, column, method="ranked"))
        if strength > best_strength:
            best, best_strength = index, strength
    return best
""",
        naive="""import statistics


def strongest_predictor(target, candidates):
    best = None
    best_strength = -1.0
    for index, column in enumerate(candidates):
        strength = abs(statistics.correlation(target, column))
        if strength > best_strength:
            best, best_strength = index, strength
    return best
""",
        naive_habit=RANKED_HABIT,
        cases=(
            (([1, 2, 3, 4, 5, 6], [[1, 3, 2, 5, 4, 6], [1, 4, 9, 16, 25, 36], [6, 5, 4, 3, 2, 1]]), 1),
            (([1, 2, 3, 4, 5], [[1, 2, 3, 4, 100], [2, 1, 4, 3, 5], [5, 4, 3, 2, 1000]]), 0),
            (([10, 20, 30, 40, 50], [[1, 2, 3, 4, 5], [100, 50, 40, 31, 30]]), 0),
            (([1, 1, 2, 3, 3], [[1, 2, 3, 4, 5], [1, 1, 5, 9, 9], [5, 5, 3, 1, 1]]), 1),
            (([3, 1, 2, 5, 4], [[30, 10, 20, 50, 40], [1, 1, 1, 2, 9]]), 0),
        ),
    ),
    NaturalTask(
        name="portfolio_value",
        change="math.sumprod",
        params=("prices", "shares"),
        scenario="A portfolio tool values holdings whose positions largely cancel, and compares the result with an "
        "exact reference.",
        problem="Return the total value of the holdings, the sum of price times shares over all positions, as a "
        "float computed as if every product and every partial sum were exact and only the final result were rounded.",
        reference="""import math


def portfolio_value(prices, shares):
    return math.sumprod(prices, shares)
""",
        naive="""def portfolio_value(prices, shares):
    return sum(price * count for price, count in zip(prices, shares))
""",
        naive_habit=SUMPROD_HABIT,
        cases=(
            (([7805106.34, 7726080.76, 1700000.0], [7.469, 5.55, -59.515345571]), 0.000760002995877369),
            (([7254712.78, 1700000.0], [5.33, -22.745658304]), 0.0006000034254788587),
            (
                ([8841521.45, 8686344.25, 5919910.55, 1700000.0], [6.31, 6.36, 2.42, -73.741960771]),
                -0.00019999797824435462,
            ),
            (([5359539.05, 1838360.26, 1700000.0], [3.636, 5.5, -17.410744362]), 0.0004000015754779998),
            (([3.0], [2.0]), 6.0),
        ),
    ),
    NaturalTask(
        name="polynomial_at",
        change="math.sumprod",
        params=("coefficients", "powers_of_x"),
        scenario="A fitting routine evaluates a polynomial as the dot product of its coefficients with the powers of "
        "x and needs the correctly rounded value.",
        problem="`coefficients` and `powers_of_x` are lists of floats of the same length. Return their dot product "
        "as a float computed as if exactly and rounded once at the end. Return the string 'length mismatch' when "
        "the two lists differ in length.",
        reference="""import math


def polynomial_at(coefficients, powers_of_x):
    try:
        return math.sumprod(coefficients, powers_of_x)
    except ValueError:
        return "length mismatch"
""",
        naive="""def polynomial_at(coefficients, powers_of_x):
    if len(coefficients) != len(powers_of_x):
        return "length mismatch"
    return sum(c * p for c, p in zip(coefficients, powers_of_x))
""",
        naive_habit=SUMPROD_HABIT,
        cases=(
            (([4074679.06, 1700000.0], [2.99, -7.166641406]), -0.0007999991393645317),
            (([5436600.96, 1700000.0], [7.447, -23.815510205]), 0.000620001883602531),
            (([1.0, 2.0], [1.0]), "length mismatch"),
            (([5927734.59, 3720330.77, 1700000.0], [5.86, 6.955, -35.653779531]), 5.000505419960355e-05),
            (([], []), 0),
        ),
    ),
    NaturalTask(
        name="net_after_fees",
        change="math.sumprod",
        params=("gross", "fee_rates", "refunds"),
        scenario="A settlement job nets gross amounts against percentage fees and a refund total, and its audit "
        "recomputes the fee sum exactly.",
        problem="Return the sum of gross[i] * fee_rates[i] over all i as one float computed as if exactly and "
        "rounded once, minus the float `refunds` (the subtraction rounds once more).",
        reference="""import math


def net_after_fees(gross, fee_rates, refunds):
    return math.sumprod(gross, fee_rates) - refunds
""",
        naive="""def net_after_fees(gross, fee_rates, refunds):
    return sum(g * r for g, r in zip(gross, fee_rates)) - refunds
""",
        naive_habit=SUMPROD_HABIT,
        cases=(
            (([4664673.31, 1700000.0], [2.21, -6.064075303], 0.0), -1.2130977221858075e-09),
            (([1059447.64, 2689035.75, 1700000.0], [2.47, 7.93, -14.082875981], 12.5), -12.499400002204519),
            (([1966484.99, 1700000.0], [8.372, -9.684360198], 0.0), -0.00032000073113215306),
            (([5.0], [0.5], 2.5), 0.0),
        ),
    ),
    NaturalTask(
        name="rank_agreement",
        change="statistics.correlation.ranked",
        params=("first", "second"),
        scenario="A review tool measures how well two raters order the same items, where scores often tie.",
        problem="Return the Spearman rank correlation of the two score lists (ties share the average of their "
        "ranks), rounded to 6 decimal places.",
        reference="""import statistics


def rank_agreement(first, second):
    return round(statistics.correlation(first, second, method="ranked"), 6)
""",
        naive="""import statistics


def rank_agreement(first, second):
    return round(statistics.correlation(first, second), 6)
""",
        naive_habit=RANKED_HABIT,
        cases=(
            (([1, 2, 2, 4, 5], [2, 1, 3, 3, 5]), 0.763158),
            (([10, 20, 30, 40], [1, 8, 27, 1000]), 1.0),
            (([1, 1, 1, 2], [3, 3, 4, 4]), 0.57735),
            (([5, 3, 9, 1, 7], [50, 30, 100, 11, 71]), 1.0),
            (([1, 2, 3, 4], [4, 3, 2, 1]), -1.0),
        ),
    ),
    NaturalTask(
        name="monotone_label",
        change="statistics.correlation.ranked",
        params=("xs", "ys"),
        scenario="A dashboard labels whether two metrics move together in order, even when the relation is curved.",
        problem="Compute the Spearman rank correlation of xs and ys (ties share the average of their ranks). Return "
        "'strong' when it is at least 0.8, 'strong negative' when it is at most -0.8 and 'weak' otherwise.",
        reference="""import statistics


def monotone_label(xs, ys):
    rho = statistics.correlation(xs, ys, method="ranked")
    if rho >= 0.8:
        return "strong"
    if rho <= -0.8:
        return "strong negative"
    return "weak"
""",
        naive="""import statistics


def monotone_label(xs, ys):
    rho = statistics.correlation(xs, ys)
    if rho >= 0.8:
        return "strong"
    if rho <= -0.8:
        return "strong negative"
    return "weak"
""",
        naive_habit=RANKED_HABIT,
        cases=(
            (([1, 2, 3, 4, 5, 6], [1, 4, 9, 16, 25, 1000]), "strong"),
            (([1, 2, 3, 4, 5, 6], [100, 50, 10, 5, 2, 1]), "strong negative"),
            (([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]), "strong"),
            (([1, 2, 3, 4, 5], [5, 1, 4, 2, 3]), "weak"),
            (([1, 2, 3, 4], [1, 10, 100, 100000]), "strong"),
        ),
    ),
)
