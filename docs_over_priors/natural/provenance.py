"""Where the natural slice's changelog text comes from: the pages fetched with Firecrawl and what fetching cost.

The fetched markdown itself stays outside the repository; each page is identified by
its URL, the date of the fetch and the SHA-256 of the markdown Firecrawl returned
(`fetch` prints these records). Credits are the account balance read before and after
each of the three fetch runs (1 + 9 + 7); a run stopped by a rate limit had already
saved and paid for its first nine pages, which were not fetched again.
"""

from dataclasses import dataclass

FETCH_TOOL = "Firecrawl v2 /scrape (formats=markdown, onlyMainContent=true), run by docs_over_priors.natural.fetch"
FETCHED_ON = "2026-12-02"
CREDITS_SPENT = 17


@dataclass(frozen=True)
class FetchedPage:
    url: str
    sha256: str
    characters: int
    credits_used: int
    fetched_on: str = FETCHED_ON


PAGES = (
    FetchedPage(
        "https://docs.python.org/3.14/whatsnew/3.13.html",
        "60b2251105a1dfb28a8c529a5649528fb0fc081c1e3f6210ca97b5f319a94e77",
        263013,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/whatsnew/3.14.html",
        "a4b801ce4db2e0f424d46993488c3edbf1b410c11797e2954fe8d6d30ab3756a",
        290883,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/bisect.html",
        "23faef4f6b824c41fb69fa82d4887274b69b0a5a05b615e6ac4a17314c0f4a40",
        14601,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/collections.html",
        "7201da4cc01854e463a6d29875bb62c1de9dd46496691ec04105c5ecc07bfdd3",
        74305,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/copy.html",
        "a6039f1b65e2ff723f9417264ca3349a7ff7e2fc3628fddccffef019c5bf61da",
        9508,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/datetime.html",
        "d021042d3277cd2ade97b3b9e49eb026657c734dfea6be1cf21af10bebcfb2aa",
        156121,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/decimal.html",
        "e853e19e93af2da46670704eea47809b828dc272d2b270b4e4ff1225ccd9732d",
        113822,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/fractions.html",
        "7969e393cbf7c9d1d0f9915444717df20293624a940080bdcf64dc182bae32e5",
        15863,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/functools.html",
        "73596473dae024db2ef5cdd6cd03096226044b5b990f7119c24c7fdeca042718",
        40789,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/heapq.html",
        "e6d512eb602ebfc6b0b77de3f08c0aa6fa981d899daa7aaa04f32ebccfc473ad",
        22893,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/itertools.html",
        "431fd237bc7b8016a04f42de1c171349423adc79772733d290dddd6baac5f73a",
        51052,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/math.html",
        "a9064ffef24a52bc654434b28686af93c4f63d0116c6f0c8111c85f74f4670a1",
        43210,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/operator.html",
        "13191f12230412bf5017f7134963f23eabb96566dfdcce4e755f4224f72b4a64",
        28925,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/re.html",
        "99f97166c73a4b4bd9980eddda0ab5135506070195dcfe6952253314b03929a8",
        95518,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/statistics.html",
        "e3b0f5a03b75bd070496c04b9ab3bb7b23b0c8a8bbed7edddd484168c473fe86",
        56313,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/string.html",
        "d35532073deef2cec97a6de1bdfd478a42244fefc5dd22525f46e83e5aa4ff1e",
        51298,
        1,
    ),
    FetchedPage(
        "https://docs.python.org/3.14/library/textwrap.html",
        "05b2b8248523c7799011384d7b19e9f72a592f02afad413d84a56a3b8e70efe2",
        18410,
        1,
    ),
)


def find_page(url: str) -> FetchedPage | None:
    """The fetched page a documentation link (with or without a #fragment) points into."""
    base = url.partition("#")[0]
    return next((page for page in PAGES if page.url == base), None)
