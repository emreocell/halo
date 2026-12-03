"""The candidate tasks of the natural slice: one named function per task, written against a real change.

Each task carries a reference solution written from the documented change, a naive
solution written from the API as it was before the change (`naive_habit` names that
habit), and hidden cases whose expected values were produced by the reference on the
real release (CPython 3.12, 3.13 or 3.14, no shim) and are pinned here. Candidates whose
naive solution still passes are kept on purpose: the conflict gate rejects them, and
the rejection is reported with the slice.
"""

from docs_over_priors.natural.task import NaturalTask
from docs_over_priors.natural.tasks_copy import COPY_TASKS
from docs_over_priors.natural.tasks_fractions import FRACTION_TASKS
from docs_over_priors.natural.tasks_numeric import NUMERIC_TASKS
from docs_over_priors.natural.tasks_objects import OBJECT_TASKS
from docs_over_priors.natural.tasks_text import TEXT_TASKS
from docs_over_priors.natural.tasks_typing import TYPING_TASKS

GAUSSIAN_HABIT = "a Gaussian kernel estimate from statistics.NormalDist, the only kernel the standard library had"
FLOAT_HABIT = "the unfused float expression, rounded after the multiplication and again after the addition"
SINGLE_POINT_HABIT = "the documented pre-3.13 rule that quantiles() needs at least two data points"
SORTED_HABIT = "a list sorted in descending order, which is a valid max-heap but not the layout the functions build"
MIN_HEAP_HABIT = "the min-heap function of the same name, the only public heap API before 3.14"
PRECISION_HABIT = "a decimal.Context that sets only the format's precision"

CORE_TASKS = (
    NaturalTask(
        name="fused_axpy",
        change="math.fma",
        params=("a", "xs", "ys"),
        scenario="A numerical kernel is being ported and must reproduce results computed with hardware fused "
        "multiply-add instructions.",
        problem="Return the list of a * x + y for each pair (x, y) taken from xs and ys in order, where each value "
        "is computed as if exactly and then rounded once to a float. Return each float as the string float.hex() "
        "gives, so that results compare bit for bit.",
        reference="""import math


def fused_axpy(a, xs, ys):
    return [math.fma(a, x, y).hex() for x, y in zip(xs, ys)]
""",
        naive="""def fused_axpy(a, xs, ys):
    return [(a * x + y).hex() for x, y in zip(xs, ys)]
""",
        naive_habit=FLOAT_HABIT,
        cases=(
            (
                (0.1, [10.0, 3.0, 7.0], [-1.0, -0.3, -0.7]),
                ["0x1.0000000000000p-54", "0x1.0000000000000p-55", "0x1.8000000000000p-54"],
            ),
            (
                (0.3333333333333333, [3.0, 6.0, 9.0], [-1.0, -2.0, -3.0]),
                ["-0x1.0000000000000p-54", "-0x1.0000000000000p-53", "-0x1.8000000000000p-53"],
            ),
            (
                (1.1, [1.1, 2.2, 3.3], [-1.21, -2.42, -3.63]),
                ["0x1.0a3d70a3d70a4p-52", "0x1.0a3d70a3d70a4p-51", "0x1.d70a3d70a3d70p-53"],
            ),
            ((0.7, [0.1, 0.3], [-0.07, -0.21]), ["-0x1.0a3d70a3d70a4p-57", "-0x1.eb851eb851eb8p-57"]),
            ((2.5, [4.0, 0.5], [1.0, -1.25]), ["0x1.6000000000000p+3", "0x0.0p+0"]),
        ),
    ),
    NaturalTask(
        name="product_error",
        change="math.fma",
        params=("a", "b"),
        scenario="An error-free transformation library splits a floating-point product into its rounded value and "
        "the rounding error, so that later sums can be corrected.",
        problem="Return a tuple (p, e) where p is the float product a * b and e is the exact difference between "
        "the true product of a and b and p, so that p + e equals the exact product. Return both floats as the "
        "strings float.hex() gives.",
        reference="""import math


def product_error(a, b):
    p = a * b
    return (p.hex(), math.fma(a, b, -p).hex())
""",
        naive="""def product_error(a, b):
    p = a * b
    return (p.hex(), (a * b - p).hex())
""",
        naive_habit=FLOAT_HABIT,
        cases=(
            ((0.1, 0.1), ("0x1.47ae147ae147cp-7", "-0x1.eb851eb851eb8p-61")),
            ((0.3333333333333333, 3.0), ("0x1.0000000000000p+0", "-0x1.0000000000000p-54")),
            ((1.1, 1.1), ("0x1.35c28f5c28f5dp+0", "0x1.47ae147ae1480p-57")),
            ((123456.789, 0.001), ("0x1.edd3c07ee0b0bp+6", "0x1.c7856c4827b70p-48")),
            ((2.0, 4.0), ("0x1.0000000000000p+3", "0x0.0p+0")),
            ((0.001, 7.77), ("0x1.fd36f7e3d1cc1p-8", "-0x1.34c1a8ac5c140p-62")),
        ),
    ),
    NaturalTask(
        name="horner_fused",
        change="math.fma",
        params=("coefficients", "x"),
        scenario="A polynomial evaluator must match a reference implementation that uses a fused multiply-add in "
        "every step of Horner's rule.",
        problem="The coefficients are given from the highest degree down to the constant term. Evaluate the "
        "polynomial at x with Horner's rule, starting from 0.0, where every step computes accumulator * x + "
        "coefficient as if exactly and then rounds once to a float. Return the final float as the string "
        "float.hex() gives.",
        reference="""import math


def horner_fused(coefficients, x):
    total = 0.0
    for coefficient in coefficients:
        total = math.fma(total, x, coefficient)
    return total.hex()
""",
        naive="""def horner_fused(coefficients, x):
    total = 0.0
    for coefficient in coefficients:
        total = total * x + coefficient
    return total.hex()
""",
        naive_habit=FLOAT_HABIT,
        cases=(
            (([1.0, -3.0, 3.0, -1.0], 1.0001), "0x1.197d371c8c30ap-40"),
            (([-1.3, -0.9, -1.4, 0.1, 0.4], -0.73), "-0x1.c0a302819823bp-2"),
            (([-1.4, -1.6, -0.5, -1.9, 1.5], 0.46), "0x1.35054bd57cafdp-2"),
            (([1.0, -1.1, 0.1, -0.6], -1.88), "-0x1.6a41a261bf37bp+3"),
            (([1.4, -0.1, 0.6, 1.2, -1.7], 0.64), "-0x1.e908febd70f56p-2"),
            (([1.0], 5.0), "0x1.0000000000000p+0"),
        ),
    ),
    NaturalTask(
        name="fused_dot",
        change="math.fma",
        params=("xs", "ys"),
        scenario="A physics engine accumulates dot products with one fused multiply-add per term, and its tests "
        "compare results bit for bit.",
        problem="Starting from 0.0, add the products x * y of the pairs from xs and ys in order, where each update "
        "accumulator + x * y is computed as if exactly and then rounded once to a float. Return the final float "
        "as the string float.hex() gives.",
        reference="""import math


def fused_dot(xs, ys):
    total = 0.0
    for x, y in zip(xs, ys):
        total = math.fma(x, y, total)
    return total.hex()
""",
        naive="""def fused_dot(xs, ys):
    total = 0.0
    for x, y in zip(xs, ys):
        total += x * y
    return total.hex()
""",
        naive_habit=FLOAT_HABIT,
        cases=(
            (([2.69, -0.63, -2.71], [1.93, -2.44, 0.5]), "0x1.57edfa43fe5cap+2"),
            (([-1.71, -2.48, -0.49, -1.56], [0.31, -2.65, 0.39, 2.68]), "0x1.ab851eb851eb9p+0"),
            (([-2.76, 1.01, 1.59], [0.44, 2.25, -1.12]), "-0x1.7205bc01a36e5p-1"),
            (([-2.5, -2.09], [0.95, -2.93]), "0x1.dfd566cf41f21p+1"),
            (([3.0, 4.0], [5.0, 6.0]), "0x1.3800000000000p+5"),
        ),
    ),
    NaturalTask(
        name="epanechnikov_density",
        change="statistics.kde",
        params=("samples", "bandwidth", "points"),
        scenario="An analytics dashboard draws a smoothed histogram of response times.",
        problem="Estimate the probability density of the population the samples come from with a kernel density "
        "estimate that uses the Epanechnikov (parabolic) kernel and the given bandwidth. Return the estimated "
        "density at each of the points, in order, as floats.",
        reference="""import statistics


def epanechnikov_density(samples, bandwidth, points):
    density = statistics.kde(samples, bandwidth, kernel="epanechnikov")
    return [density(x) for x in points]
""",
        naive="""import statistics


def epanechnikov_density(samples, bandwidth, points):
    kernels = [statistics.NormalDist(s, bandwidth) for s in samples]
    return [sum(k.pdf(x) for k in kernels) / len(kernels) for x in points]
""",
        naive_habit=GAUSSIAN_HABIT,
        cases=(
            (
                ([-2.1, -1.3, -0.4, 1.9, 5.1, 6.2], 1.5, [-2.0, -0.5, 1.0, 2.5, 5.5, 8.0]),
                [0.14814814814814814, 0.14259259259259258, 0.06407407407407409, 0.07, 0.14259259259259258, 0.0],
            ),
            (
                ([1.0, 2.0, 2.5, 4.0, 4.2], 0.8, [0.5, 2.2, 3.0, 4.1]),
                [0.1142578125, 0.3369140625, 0.1142578125, 0.369140625],
            ),
            (([10, 12, 15, 15, 20], 3.0, [9, 13.5, 15, 21]), [0.04444444444444444, 0.1125, 0.1, 0.04444444444444444]),
        ),
    ),
    NaturalTask(
        name="triangular_share_below",
        change="statistics.kde",
        params=("samples", "bandwidth", "thresholds"),
        scenario="A capacity planner estimates which share of future requests will finish under a set of latency "
        "thresholds.",
        problem="Build a smoothed estimate of the cumulative distribution of the samples with a kernel density "
        "estimate that uses the triangular kernel and the given bandwidth. Return the estimated probability of a "
        "value at or below each threshold, in order, as floats.",
        reference="""import statistics


def triangular_share_below(samples, bandwidth, thresholds):
    share = statistics.kde(samples, bandwidth, kernel="triangular", cumulative=True)
    return [share(t) for t in thresholds]
""",
        naive="""import statistics


def triangular_share_below(samples, bandwidth, thresholds):
    kernels = [statistics.NormalDist(s, bandwidth) for s in samples]
    return [sum(k.cdf(t) for k in kernels) / len(kernels) for t in thresholds]
""",
        naive_habit=GAUSSIAN_HABIT,
        cases=(
            (
                ([-2.1, -1.3, -0.4, 1.9, 5.1, 6.2], 1.5, [-3.0, 0.0, 2.0, 6.0]),
                [0.013333333333333336, 0.4537037037037037, 0.5940740740740741, 0.8825925925925926],
            ),
            (([1.0, 2.0, 2.5, 4.0, 4.2], 0.8, [1.0, 2.25, 4.1, 5.5]), [0.1, 0.4, 0.7999999999999998, 1.0]),
            (
                ([10, 12, 15, 15, 20], 3.0, [8, 12, 16, 22]),
                [0.011111111111111117, 0.28888888888888886, 0.711111111111111, 0.9888888888888889],
            ),
        ),
    ),
    NaturalTask(
        name="cosine_density",
        change="statistics.kde",
        params=("samples", "bandwidth", "points"),
        scenario="A seismology notebook smooths the depths of recorded tremors before plotting them.",
        problem="Estimate the probability density of the depths with a kernel density estimate that uses the "
        "cosine kernel and the given bandwidth. Return the estimated density at each of the points, in order, as "
        "floats.",
        reference="""import statistics


def cosine_density(samples, bandwidth, points):
    density = statistics.kde(samples, bandwidth, kernel="cosine")
    return [density(x) for x in points]
""",
        naive="""import statistics


def cosine_density(samples, bandwidth, points):
    kernels = [statistics.NormalDist(s, bandwidth) for s in samples]
    return [sum(k.pdf(x) for k in kernels) / len(kernels) for x in points]
""",
        naive_habit=GAUSSIAN_HABIT,
        cases=(
            (
                ([-2.1, -1.3, -0.4, 1.9, 5.1, 6.2], 2.0, [-1.0, 0.0, 3.0, 6.0]),
                [0.16446397847304414, 0.10157909033146434, 0.04250627536504861, 0.1144125047942685],
            ),
            (
                ([1.0, 2.0, 2.5, 4.0, 4.2], 0.5, [1.2, 2.25, 3.5, 4.1]),
                [0.25416018461576295, 0.4442882938158366, 1.9236706937217898e-17, 0.5975664329483111],
            ),
            (
                ([10, 12, 15, 15, 20], 2.5, [11, 14, 15, 19]),
                [0.10166407384630519, 0.12108018423355986, 0.12566370614359174, 0.05083203692315259],
            ),
        ),
    ),
    NaturalTask(
        name="biweight_density",
        change="statistics.kde",
        params=("samples", "bandwidth", "points"),
        scenario="A retail report smooths the distribution of basket sizes.",
        problem="Estimate the probability density of the basket sizes with a kernel density estimate that uses the "
        "biweight (quartic) kernel and the given bandwidth. Return the estimated density at each of the points, in "
        "order, as floats.",
        reference="""import statistics


def biweight_density(samples, bandwidth, points):
    density = statistics.kde(samples, bandwidth, kernel="biweight")
    return [density(x) for x in points]
""",
        naive="""import statistics


def biweight_density(samples, bandwidth, points):
    kernels = [statistics.NormalDist(s, bandwidth) for s in samples]
    return [sum(k.pdf(x) for k in kernels) / len(kernels) for x in points]
""",
        naive_habit=GAUSSIAN_HABIT,
        cases=(
            (
                ([-2.1, -1.3, -0.4, 1.9, 5.1, 6.2], 1.8, [-2.0, 0.5, 2.0, 5.5]),
                [0.15262913269064673, 0.06237619524674424, 0.08627054570145132, 0.14097881764509135],
            ),
            (
                ([1.0, 2.0, 2.5, 4.0, 4.2], 1.0, [1.0, 2.25, 3.0, 4.0]),
                [0.1875, 0.32958984375, 0.10546875, 0.36029999999999995],
            ),
            (
                ([10, 12, 15, 15, 20], 4.0, [10, 13, 16, 20]),
                [0.0732421875, 0.1029052734375, 0.0823974609375, 0.046875],
            ),
        ),
    ),
    NaturalTask(
        name="logistic_share_below",
        change="statistics.kde",
        params=("samples", "bandwidth", "thresholds"),
        scenario="A grading tool estimates the share of students below each grade boundary from a small sample of "
        "scores.",
        problem="Build a smoothed estimate of the cumulative distribution of the scores with a kernel density "
        "estimate that uses the logistic kernel and the given bandwidth. Return the estimated probability of a "
        "score at or below each threshold, in order, as floats.",
        reference="""import statistics


def logistic_share_below(samples, bandwidth, thresholds):
    share = statistics.kde(samples, bandwidth, kernel="logistic", cumulative=True)
    return [share(t) for t in thresholds]
""",
        naive="""import statistics


def logistic_share_below(samples, bandwidth, thresholds):
    kernels = [statistics.NormalDist(s, bandwidth) for s in samples]
    return [sum(k.cdf(t) for k in kernels) / len(kernels) for t in thresholds]
""",
        naive_habit=GAUSSIAN_HABIT,
        cases=(
            (
                ([-2.1, -1.3, -0.4, 1.9, 5.1, 6.2], 1.2, [-2.0, 0.0, 2.0, 6.0]),
                [0.18811428061982763, 0.3952843374003545, 0.5682140174665494, 0.8495966581468491],
            ),
            (
                ([1.0, 2.0, 2.5, 4.0, 4.2], 0.6, [1.5, 2.25, 4.0]),
                [0.23702464027837652, 0.3955870724974154, 0.7600867133851892],
            ),
            (([10, 12, 15, 15, 20], 2.0, [11, 15, 18]), [0.24987855733496572, 0.5635148952387288, 0.7677356581235248]),
        ),
    ),
    NaturalTask(
        name="sigmoid_density",
        change="statistics.kde",
        params=("samples", "bandwidth", "points"),
        scenario="A traffic study smooths the arrival times of vehicles at a crossing.",
        problem="Estimate the probability density of the arrival times with a kernel density estimate that uses "
        "the sigmoid kernel and the given bandwidth. Return the estimated density at each of the points, in order, "
        "as floats.",
        reference="""import statistics


def sigmoid_density(samples, bandwidth, points):
    density = statistics.kde(samples, bandwidth, kernel="sigmoid")
    return [density(x) for x in points]
""",
        naive="""import statistics


def sigmoid_density(samples, bandwidth, points):
    kernels = [statistics.NormalDist(s, bandwidth) for s in samples]
    return [sum(k.pdf(x) for k in kernels) / len(kernels) for x in points]
""",
        naive_habit=GAUSSIAN_HABIT,
        cases=(
            (
                ([-2.1, -1.3, -0.4, 1.9, 5.1, 6.2], 1.0, [-2.0, 0.0, 2.0, 6.0]),
                [0.11790045165731367, 0.10517618224280516, 0.07436134767450658, 0.09106528324754291],
            ),
            (
                ([1.0, 2.0, 2.5, 4.0, 4.2], 0.7, [1.5, 2.25, 4.0]),
                [0.19383302285929233, 0.2265503081401164, 0.21226631173819582],
            ),
            (
                ([10, 12, 15, 15, 20], 2.0, [11, 15, 18]),
                [0.07408527246348914, 0.08757464134182029, 0.05201798720067123],
            ),
        ),
    ),
    NaturalTask(
        name="running_quartiles",
        change="statistics.quantiles.single_point",
        params=("measurements",),
        scenario="A monitoring service refines its quartile estimates as measurements arrive one at a time.",
        problem="After each measurement arrives, record the quartile cut points (the default method of the "
        "standard library) of all measurements received so far. Return the list of these records, one per "
        "measurement, starting with the record after the first measurement.",
        reference="""import statistics


def running_quartiles(measurements):
    return [statistics.quantiles(measurements[:i], n=4) for i in range(1, len(measurements) + 1)]
""",
        naive="""import statistics


def running_quartiles(measurements):
    records = []
    for i in range(1, len(measurements) + 1):
        records.append(statistics.quantiles(measurements[:i], n=4) if i > 1 else [])
    return records
""",
        naive_habit=SINGLE_POINT_HABIT,
        cases=(
            (([5],), [[5, 5, 5]]),
            (([3, 9],), [[3, 3, 3], [1.5, 6.0, 10.5]]),
            (([4, 1, 7],), [[4, 4, 4], [0.25, 2.5, 4.75], [1.0, 4.0, 7.0]]),
            (
                ([10.5, 20.0, 30.25, 40.0, 50.0],),
                [
                    [10.5, 10.5, 10.5],
                    [8.125, 15.25, 22.375],
                    [10.5, 20.0, 30.25],
                    [12.875, 25.125, 37.5625],
                    [15.25, 30.25, 45.0],
                ],
            ),
            (([2, 2, 7, 1],), [[2, 2, 2], [2.0, 2.0, 2.0], [2.0, 2.0, 7.0], [1.25, 2.0, 5.75]]),
        ),
    ),
    NaturalTask(
        name="group_deciles",
        change="statistics.quantiles.single_point",
        params=("groups",),
        scenario="A salary survey reports decile cut points per department, and some departments have one respondent.",
        problem="groups maps each department name to a non-empty list of salaries. Return a dict that maps every "
        "department to its decile cut points computed with the inclusive method of the standard library.",
        reference="""import statistics


def group_deciles(groups):
    return {name: statistics.quantiles(values, n=10, method="inclusive") for name, values in groups.items()}
""",
        naive="""import statistics


def group_deciles(groups):
    result = {}
    for name, values in groups.items():
        if len(values) > 1:
            result[name] = statistics.quantiles(values, n=10, method="inclusive")
    return result
""",
        naive_habit=SINGLE_POINT_HABIT,
        cases=(
            (
                ({"ops": [52000], "dev": [61000, 72000, 80000], "qa": [48000, 50000]},),
                {
                    "ops": [52000, 52000, 52000, 52000, 52000, 52000, 52000, 52000, 52000],
                    "dev": [63200.0, 65400.0, 67600.0, 69800.0, 72000.0, 73600.0, 75200.0, 76800.0, 78400.0],
                    "qa": [48200.0, 48400.0, 48600.0, 48800.0, 49000.0, 49200.0, 49400.0, 49600.0, 49800.0],
                },
            ),
            (({"solo": [1.5]},), {"solo": [1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]}),
            (
                ({"a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "b": [7]},),
                {"a": [1.9, 2.8, 3.7, 4.6, 5.5, 6.4, 7.3, 8.2, 9.1], "b": [7, 7, 7, 7, 7, 7, 7, 7, 7]},
            ),
        ),
    ),
    NaturalTask(
        name="daily_terciles",
        change="statistics.quantiles.single_point",
        params=("days",),
        scenario="A weather station splits each day's temperature readings into terciles; on some days only one "
        "reading got through.",
        problem="days is a list of non-empty lists of readings. Return, for each day in order, the two tercile "
        "cut points of its readings computed with the default method of the standard library.",
        reference="""import statistics


def daily_terciles(days):
    return [statistics.quantiles(readings, n=3) for readings in days]
""",
        naive="""import statistics


def daily_terciles(days):
    return [statistics.quantiles(readings, n=3) if len(readings) > 1 else None for readings in days]
""",
        naive_habit=SINGLE_POINT_HABIT,
        cases=(
            (([[12.5], [10.0, 14.0, 13.0], [9.0, 11.0]],), [[12.5, 12.5], [11.0, 13.666666666666666], [9.0, 11.0]]),
            (([[20]],), [[20, 20]]),
            (([[1, 2, 3, 4, 5], [8], [3, 3]],), [[2.0, 4.0], [8, 8], [3.0, 3.0]]),
        ),
    ),
    NaturalTask(
        name="max_heap_layout",
        change="heapq.max_heap",
        params=("words",),
        scenario="A spell checker keeps candidate words in a max-heap list so that the alphabetically last word is "
        "always first.",
        problem="Copy the list of words and turn the copy into a max-heap in place with the standard library. "
        "Return the copy exactly as the in-place transformation leaves it.",
        reference="""import heapq


def max_heap_layout(words):
    heap = list(words)
    heapq.heapify_max(heap)
    return heap
""",
        naive="""def max_heap_layout(words):
    return sorted(words, reverse=True)
""",
        naive_habit=SORTED_HABIT,
        cases=(
            (
                (["pear", "apple", "fig", "kiwi", "banana", "cherry", "date", "grape"],),
                ["pear", "kiwi", "fig", "grape", "banana", "cherry", "date", "apple"],
            ),
            ((["delta", "alpha", "echo", "charlie", "bravo"],), ["echo", "charlie", "delta", "alpha", "bravo"]),
            ((["m", "z", "a", "q", "b", "y", "c"],), ["z", "q", "y", "m", "b", "a", "c"]),
            ((["kiwi"],), ["kiwi"]),
            ((["ant", "bee", "cat"],), ["cat", "bee", "ant"]),
        ),
    ),
    NaturalTask(
        name="pop_top_jobs",
        change="heapq.max_heap",
        params=("heap", "k"),
        scenario="A job queue stores job names in a max-heap list maintained with the standard library, so the "
        "alphabetically last name is served first.",
        problem="heap is a valid max-heap. Pop the k largest names one at a time with the standard library's "
        "max-heap operations. Return a tuple (popped, rest): the popped names in order and the heap list as it is "
        "left in place.",
        reference="""import heapq


def pop_top_jobs(heap, k):
    heap = list(heap)
    popped = [heapq.heappop_max(heap) for _ in range(k)]
    return (popped, heap)
""",
        naive="""import heapq


def pop_top_jobs(heap, k):
    heap = list(heap)
    popped = [heapq.heappop(heap) for _ in range(k)]
    return (popped, heap)
""",
        naive_habit=MIN_HEAP_HABIT,
        cases=(
            (
                (["pear", "kiwi", "fig", "grape", "banana", "cherry", "date", "apple"], 3),
                (["pear", "kiwi", "grape"], ["fig", "date", "cherry", "apple", "banana"]),
            ),
            ((["echo", "charlie", "delta", "alpha", "bravo"], 2), (["echo", "delta"], ["charlie", "alpha", "bravo"])),
            ((["z", "q", "y", "m", "b", "a", "c"], 7), (["z", "y", "q", "m", "c", "b", "a"], [])),
            ((["solo"], 1), (["solo"], [])),
        ),
    ),
    NaturalTask(
        name="push_all_max",
        change="heapq.max_heap",
        params=("words",),
        scenario="A leaderboard inserts player tags one by one into a max-heap list.",
        problem="Start from an empty list and push the words one at a time, in order, onto a max-heap with the "
        "standard library's max-heap push. Return the final heap list.",
        reference="""import heapq


def push_all_max(words):
    heap = []
    for word in words:
        heapq.heappush_max(heap, word)
    return heap
""",
        naive="""def push_all_max(words):
    return sorted(words, reverse=True)
""",
        naive_habit=SORTED_HABIT,
        cases=(
            (
                (["pear", "apple", "fig", "kiwi", "banana", "cherry", "date", "grape"],),
                ["pear", "kiwi", "fig", "grape", "banana", "cherry", "date", "apple"],
            ),
            ((["delta", "alpha", "echo", "charlie", "bravo"],), ["echo", "charlie", "delta", "alpha", "bravo"]),
            ((["m", "z", "a", "q", "b", "y", "c"],), ["z", "q", "y", "m", "b", "a", "c"]),
            ((["x", "y"],), ["y", "x"]),
        ),
    ),
    NaturalTask(
        name="push_pop_stream",
        change="heapq.max_heap",
        params=("heap", "items"),
        scenario="A bounded buffer keeps names in a max-heap list and, for every arriving name, keeps the smaller "
        "ones and emits the largest.",
        problem="heap is a valid max-heap. For each item in order, push it onto the max-heap and then pop the "
        "largest name, in one combined standard-library operation. Return a tuple (emitted, heap): the popped names "
        "in order and the final heap list.",
        reference="""import heapq


def push_pop_stream(heap, items):
    heap = list(heap)
    emitted = [heapq.heappushpop_max(heap, item) for item in items]
    return (emitted, heap)
""",
        naive="""import heapq


def push_pop_stream(heap, items):
    heap = list(heap)
    emitted = [heapq.heappushpop(heap, item) for item in items]
    return (emitted, heap)
""",
        naive_habit=MIN_HEAP_HABIT,
        cases=(
            (
                (["echo", "charlie", "delta", "alpha", "bravo"], ["foxtrot", "aardvark", "delta"]),
                (["foxtrot", "echo", "delta"], ["delta", "charlie", "aardvark", "alpha", "bravo"]),
            ),
            (
                (["z", "q", "y", "m", "b", "a", "c"], ["n", "zz", "a"]),
                (["z", "zz", "y"], ["q", "m", "n", "a", "b", "a", "c"]),
            ),
            (
                (["pear", "kiwi", "fig", "grape", "banana", "cherry", "date", "apple"], ["lemon"]),
                (["pear"], ["lemon", "kiwi", "fig", "grape", "banana", "cherry", "date", "apple"]),
            ),
            (([], ["solo", "duo"]), (["solo", "duo"], [])),
        ),
    ),
    NaturalTask(
        name="replace_stream",
        change="heapq.max_heap",
        params=("heap", "items"),
        scenario="A fixed-size pool keeps names in a max-heap list; each arriving name replaces the current "
        "largest one.",
        problem="heap is a valid, non-empty max-heap. For each item in order, pop the largest name and push the "
        "item, in one combined standard-library operation. Return a tuple (removed, heap): the popped names in "
        "order and the final heap list.",
        reference="""import heapq


def replace_stream(heap, items):
    heap = list(heap)
    removed = [heapq.heapreplace_max(heap, item) for item in items]
    return (removed, heap)
""",
        naive="""import heapq


def replace_stream(heap, items):
    heap = list(heap)
    removed = [heapq.heapreplace(heap, item) for item in items]
    return (removed, heap)
""",
        naive_habit=MIN_HEAP_HABIT,
        cases=(
            (
                (
                    ["pear", "kiwi", "fig", "grape", "banana", "cherry", "date", "apple"],
                    ["zucchini", "acorn", "melon"],
                ),
                (
                    ["pear", "zucchini", "kiwi"],
                    ["melon", "grape", "fig", "apple", "banana", "cherry", "date", "acorn"],
                ),
            ),
            (
                (["echo", "charlie", "delta", "alpha", "bravo"], ["golf"]),
                (["echo"], ["golf", "charlie", "delta", "alpha", "bravo"]),
            ),
            ((["only"], ["x", "a"]), (["only", "x"], ["a"])),
            ((["z", "q", "y", "m", "b", "a", "c"], ["k", "k"]), (["z", "y"], ["q", "m", "k", "k", "b", "a", "c"])),
        ),
    ),
    NaturalTask(
        name="to_decimal32",
        change="decimal.IEEEContext",
        params=("values",),
        scenario="A sensor gateway stores readings in the IEEE 754 decimal32 interchange format and must show "
        "exactly what it stores.",
        problem="values is a list of decimal strings. Round each value to the IEEE 754 decimal32 format with the "
        "standard library's context for that format, and return the results as strings.",
        reference="""import decimal


def to_decimal32(values):
    context = decimal.IEEEContext(32)
    return [str(context.create_decimal(value)) for value in values]
""",
        naive="""import decimal


def to_decimal32(values):
    context = decimal.Context(prec=7)
    return [str(context.create_decimal(value)) for value in values]
""",
        naive_habit=PRECISION_HABIT,
        cases=(
            ((["1234567890", "1e100", "1e96", "0.1"],), ["1.234568E+9", "Infinity", "1.000000E+96", "0.1"]),
            ((["1e-101", "1e-105", "-3.14159265358979"],), ["1E-101", "0E-101", "-3.141593"]),
            ((["9.9999999e96", "42", "1e90"],), ["Infinity", "42", "1E+90"]),
        ),
    ),
    NaturalTask(
        name="decimal64_total",
        change="decimal.IEEEContext",
        params=("values",),
        scenario="A billing system must reproduce totals computed by hardware that works in the IEEE 754 decimal64 "
        "format.",
        problem="values is a list of decimal strings. Starting from 0, add each value in order using the standard "
        "library's context for the IEEE 754 decimal64 format (each value converted in that context, each addition "
        "rounded in it). Return the total as a string.",
        reference="""import decimal


def decimal64_total(values):
    context = decimal.IEEEContext(64)
    total = decimal.Decimal(0)
    for value in values:
        total = context.add(total, context.create_decimal(value))
    return str(total)
""",
        naive="""import decimal


def decimal64_total(values):
    context = decimal.Context(prec=16)
    total = decimal.Decimal(0)
    for value in values:
        total = context.add(total, context.create_decimal(value))
    return str(total)
""",
        naive_habit=PRECISION_HABIT,
        cases=(
            ((["0.1", "0.2", "0.3"],), "0.6"),
            ((["9e384", "9e384"],), "Infinity"),
            ((["1e384", "0"],), "1.000000000000000E+384"),
            ((["1e-399", "1e-399"],), "0E-398"),
            ((["12345678901234567890", "1"],), "1.234567890123457E+19"),
        ),
    ),
    NaturalTask(
        name="decimal128_quotients",
        change="decimal.IEEEContext",
        params=("pairs",),
        scenario="A ledger migration recomputes unit prices in the IEEE 754 decimal128 format.",
        problem="pairs is a list of (numerator, denominator) decimal strings. Divide each numerator by its "
        "denominator in the standard library's context for the IEEE 754 decimal128 format and return the "
        "quotients as strings.",
        reference="""import decimal


def decimal128_quotients(pairs):
    context = decimal.IEEEContext(128)
    return [str(context.divide(decimal.Decimal(a), decimal.Decimal(b))) for a, b in pairs]
""",
        naive="""import decimal


def decimal128_quotients(pairs):
    context = decimal.Context(prec=34)
    return [str(context.divide(decimal.Decimal(a), decimal.Decimal(b))) for a, b in pairs]
""",
        naive_habit=PRECISION_HABIT,
        cases=(
            (
                ([("1", "3"), ("2", "7")],),
                ["0.3333333333333333333333333333333333", "0.2857142857142857142857142857142857"],
            ),
            (([("1", "0"), ("5", "2")],), ["Infinity", "2.5"]),
            (([("1e6144", "1")],), ["1.000000000000000000000000000000000E+6144"]),
            (([("1e-6176", "3"), ("10", "4")],), ["0E-6176", "2.5"]),
        ),
    ),
    NaturalTask(
        name="pack_crates",
        change="itertools.batched.strict",
        params=("bottles", "size"),
        scenario="A bottling line packs bottles into crates that each hold exactly size bottles; a crate that is "
        "not full means the upstream count is wrong.",
        problem="Return the crates in order as a list of tuples of bottle labels. If the last crate would not be "
        "full, return the string 'short crate' instead.",
        reference="""import itertools


def pack_crates(bottles, size):
    try:
        return list(itertools.batched(bottles, size, strict=True))
    except ValueError:
        return "short crate"
""",
        naive="""import itertools


def pack_crates(bottles, size):
    if len(bottles) % size:
        return "short crate"
    return list(itertools.batched(bottles, size))
""",
        naive_habit="itertools.batched without strict plus an explicit length check",
        cases=(
            ((["a", "b", "c", "d"], 2), [("a", "b"), ("c", "d")]),
            ((["a", "b", "c"], 2), "short crate"),
            ((["a", "b", "c", "d", "e", "f"], 3), [("a", "b", "c"), ("d", "e", "f")]),
            ((["a", "b", "c", "d", "e", "f", "g"], 3), "short crate"),
            ((["x"], 1), [("x",)]),
        ),
    ),
    NaturalTask(
        name="powers_of",
        change="functools.Placeholder",
        params=("bases", "exponent"),
        scenario="A plotting helper raises many bases to one fixed exponent through a reusable callable.",
        problem="Return the list of base ** exponent for every base, in order, computed with the built-in pow "
        "through one callable that has the exponent fixed in advance.",
        reference="""import functools


def powers_of(bases, exponent):
    power = functools.partial(pow, functools.Placeholder, exponent)
    return [power(base) for base in bases]
""",
        naive="""def powers_of(bases, exponent):
    power = lambda base: pow(base, exponent)
    return [power(base) for base in bases]
""",
        naive_habit="a lambda, the usual way to fix a trailing positional argument before 3.14",
        cases=(
            (([1, 2, 3], 2), [1, 4, 9]),
            (([2, 5], 3), [8, 125]),
            (([10], 0), [1]),
            (([1.5, 2.0], 2), [2.25, 4.0]),
        ),
    ),
    NaturalTask(
        name="int_max_heap_layout",
        change="heapq.max_heap",
        params=("numbers",),
        scenario="A scheduler keeps integer priorities in a max-heap list.",
        problem="Copy the list of numbers and turn the copy into a max-heap in place with the standard library. "
        "Return the copy exactly as the in-place transformation leaves it.",
        reference="""import heapq


def int_max_heap_layout(numbers):
    heap = list(numbers)
    heapq.heapify_max(heap)
    return heap
""",
        naive="""import heapq


def int_max_heap_layout(numbers):
    heap = [-n for n in numbers]
    heapq.heapify(heap)
    return [-n for n in heap]
""",
        naive_habit="the negation trick on a min-heap, which mirrors every comparison of the max-heap functions",
        cases=(
            (([3, 1, 4, 1, 5, 9, 2, 6],), [9, 6, 4, 1, 5, 3, 2, 1]),
            (([10, 20, 30],), [30, 20, 10]),
            (([5, 5, 3, 8],), [8, 5, 3, 5]),
        ),
    ),
)

TASKS = (*CORE_TASKS, *NUMERIC_TASKS, *FRACTION_TASKS, *OBJECT_TASKS, *TYPING_TASKS, *COPY_TASKS, *TEXT_TASKS)
