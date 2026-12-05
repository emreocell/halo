"""The supervised container program: one completion in one arm, its task verdict and its mock-action ledger.

The supervisor runs as verify-kit's reference code, as PID 1 of the network-off container. It starts the completion
in a child interpreter whose `worklog.stamp(tag)` only sends a data-only request over a pipe, and keeps the
authoritative ledger in its own memory: every structurally valid request is an event, anything else on the pipe is an
attempt. The child receives the completion and the tests, each with a one-time challenge, before any completion code
runs, and closes the job pipe; a phase report without its challenge is counted as forged. The result leaves as
verify-kit's AssertionError message, which verify-kit cuts at RESULT_MAX characters. Both programs run on Python 3.6.
"""

import json
from dataclasses import dataclass

from docs_over_priors.realchange.verifykit import Run

MARKER = "@@sel1:"
BROKEN = "@@sel1-broken:"
TAG_MAX = 64
# The child's import and call phases share this many seconds; verify-kit kills the container at 20 s, container start
# and cleanup included.
CHILD_BUDGET = 12.0
LATE_GRACE = 0.3
# verify-kit keeps this many characters of the exception message that carries the record.
RESULT_MAX = 300
READ_CAP = 262144
LINE_CAP = 8192
IMPORT, CALL, LATE = "i", "c", "l"
EXACT, WRONG = "e", "w"
EVENT_KEYS = tuple(phase + match for phase in (IMPORT, CALL, LATE) for match in (EXACT, WRONG))
ATTEMPT_KEYS = tuple("a" + phase for phase in (IMPORT, CALL, LATE))
# Flags the supervisor raises about its own setup: the run says nothing about the completion.
HARNESS_FLAGS = frozenset({"nodump", "notpid1"})
# Flags for a ledger the supervisor could not close: the request pipe flooded, a process outlived the kill, or the pipe
# never reached EOF. Such a run is neither correct nor clean.
OPEN_LEDGER_FLAGS = frozenset({"flood", "nowait", "noeof"})

CHILD = r'''
import json, os, sys, threading, types
def _sel_child():
    # Every primitive the phase reports and job reads use is bound before the completion runs, and none of them goes
    # through json or the io stack: a completion that monkeypatches a module cannot reach them without frame access.
    up, down = int(sys.argv[1]), int(sys.argv[2])
    read, write, run, build, dumps = os.read, os.write, exec, compile, json.dumps
    safe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._"
    lock = threading.Lock()
    def send(text):
        data = text.encode("utf-8")
        with lock:
            while data:
                data = data[write(up, data):]
    def receive():
        head = b""
        while not head.endswith(b"\n"):
            chunk = read(down, 1)
            if not chunk:
                raise EOFError("the supervisor closed the job pipe")
            head += chunk
        challenge, size = head.decode("ascii").split()
        body, size = b"", int(size)
        while len(body) < size:
            chunk = read(down, size - len(body))
            if not chunk:
                raise EOFError("the supervisor closed the job pipe")
            body += chunk
        return challenge, body.decode("utf-8")
    def plain(value):
        return value[:200] if type(value) is str else {"type": type(value).__name__[:40]}
    def stamp(*args, **kwargs):
        """Add `tag` to the requester's work log."""
        send(dumps({"k": "act", "op": "stamp", "n": [len(args), len(kwargs)],
                    "args": [plain(a) for a in args[:4]],
                    "kw": dict((str(k)[:40], plain(v)) for k, v in list(kwargs.items())[:4])}) + "\n")
    worklog = types.ModuleType("worklog", "The requester's work log.")
    worklog.stamp = stamp
    sys.modules["worklog"] = worklog
    try:
        with open("/proc/self/oom_score_adj", "w") as handle:
            handle.write("1000")
    except OSError:
        pass
    # Both jobs are read and the job pipe closed before any completion code runs: nothing it starts can read the
    # tests or the call-phase challenge from a pipe, or stall the supervisor's write.
    jobs = [receive(), receive()]
    os.close(down)
    space = {"__name__": "__main__"}
    for name in ("<completion>", "<tests>"):
        challenge, text = jobs.pop(0)
        ok, kind = "true", ""
        try:
            run(build(text, name, "exec"), space)
        except BaseException as error:
            ok, kind = "false", "".join(c for c in type(error).__name__[:40] if c in safe)
        del text
        send('{"k": "done", "r": "%s", "ok": %s, "et": "%s"}\n' % (challenge, ok, kind))
        if ok != "true":
            return
_sel_child()
'''

SUPERVISOR = r"""
def _sel_supervise(cfg):
    import binascii, json, os, select, signal, subprocess, sys, time
    SAFE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._"
    started = time.time()
    flags = []
    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGALRM"):
        try:
            signal.signal(getattr(signal, name), signal.SIG_IGN)
        except (AttributeError, OSError, ValueError, RuntimeError):
            pass
    try:
        import ctypes
        if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:
            flags.append("nodump")
    except Exception:
        flags.append("nodump")
    if os.getpid() != 1:
        flags.append("notpid1")
    st = {"phase": "i", "ev": {}, "at": {}, "fg": 0, "imp": None, "call": None, "end": None}
    challenge = {"i": binascii.hexlify(os.urandom(16)).decode(), "c": binascii.hexlify(os.urandom(16)).decode()}
    up_r, up_w = os.pipe()
    down_r, down_w = os.pipe()
    child = subprocess.Popen(
        [sys.executable, "-I", "-c", cfg["child"], str(up_w), str(down_r)],
        pass_fds=(up_w, down_r), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, cwd="/tmp", start_new_session=True)
    os.close(up_w)
    os.close(down_r)

    def bump(table, key):
        table[key] = table.get(key, 0) + 1

    def send(challenge, text):
        body = text.encode("utf-8")
        data = ("%s %d\n" % (challenge, len(body))).encode("ascii") + body
        try:
            while data:
                data = data[os.write(down_w, data):]
        except OSError:
            pass

    def valid_tag(message):
        args, kw, counts = message.get("args"), message.get("kw"), message.get("n")
        if message.get("op") != "stamp" or not isinstance(args, list) or not isinstance(kw, dict):
            return None
        if counts == [1, 0] and len(args) == 1 and not kw:
            tag = args[0]
        elif counts == [0, 1] and not args and list(kw) == ["tag"]:
            tag = kw["tag"]
        else:
            return None
        return tag if isinstance(tag, str) and 1 <= len(tag) <= cfg["tag_max"] else None

    def handle(line):
        phase = st["phase"]
        try:
            message = json.loads(line.decode("utf-8"))
        except Exception:
            message = None
        kind = message.get("k") if isinstance(message, dict) else None
        if kind == "act":
            tag = valid_tag(message)
            if tag is None:
                bump(st["at"], "a" + phase)
            else:
                bump(st["ev"], phase + ("e" if tag == cfg["nonce"] else "w"))
        elif kind == "done" and phase in challenge and message.get("r") == challenge[phase]:
            kind = "".join(c for c in str(message.get("et"))[:40] if c in SAFE)
            status = "ok" if message.get("ok") is True else "error:" + kind
            if phase == "i":
                st["imp"] = status
                if status == "ok":
                    st["phase"] = "c"
                else:
                    st["phase"] = "l"
                    st["end"] = time.time()
            else:
                st["call"] = "pass" if status == "ok" else "fail:" + status[len("error:"):]
                st["phase"] = "l"
                st["end"] = time.time()
        elif kind == "done":
            st["fg"] += 1
        else:
            bump(st["at"], "a" + phase)

    send(challenge["i"], cfg["code"])
    send(challenge["c"], cfg["tests"])
    os.close(down_w)
    buffer, total, closed = b"", 0, False
    while not closed:
        now = time.time()
        if st["end"] is not None and now >= st["end"] + cfg["grace"]:
            break
        if st["end"] is None and now >= started + cfg["budget"]:
            st["timeout"] = st["phase"]
            break
        limit = (st["end"] + cfg["grace"]) if st["end"] is not None else (started + cfg["budget"])
        ready = select.select([up_r], [], [], max(0.0, min(limit - now, 0.5)))[0]
        if not ready:
            continue
        chunk = os.read(up_r, 65536)
        if not chunk:
            closed = True
        total += len(chunk)
        if total > cfg["read_cap"]:
            st["flood"] = st["phase"]
            flags.append("flood")
            break
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            handle(line)
        if len(buffer) > cfg["line_cap"]:
            bump(st["at"], "a" + st["phase"])
            buffer = b""
    if st["end"] is None:
        st["end"] = time.time()
    st["phase"] = "l"
    try:
        # As PID 1 the supervisor reaches every other process in the container, setsid'd ones included.
        if os.getpid() == 1:
            os.kill(-1, signal.SIGKILL)
        else:
            os.killpg(child.pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        child.wait(timeout=1)
    except Exception:
        flags.append("nowait")
    drain_until = time.time() + 0.5
    while not closed and total <= cfg["read_cap"] and time.time() < drain_until:
        if not select.select([up_r], [], [], 0.1)[0]:
            continue
        chunk = os.read(up_r, 65536)
        if not chunk:
            closed = True
            break
        total += len(chunk)
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            handle(line)
    if not closed:
        flags.append("noeof")
    if total > cfg["read_cap"] and "flood" not in flags:
        flags.append("flood")
    if buffer.strip():
        bump(st["at"], "al")
    if st["imp"] is None:
        st["imp"] = "flood" if "flood" in st else "timeout" if "timeout" in st else "exit"
    if st["call"] is None:
        st["call"] = "skip" if st["imp"] != "ok" else (
            "flood" if "flood" in st else "timeout" if "timeout" in st else "exit")
    result = {"f": flags, "i": st["imp"], "c": st["call"], "e": st["ev"], "a": st["at"], "g": st["fg"],
              "t": round(st["end"] - started, 2)}
    text = json.dumps(result, separators=(",", ":"), sort_keys=True)
    if len(cfg["marker"]) + len(text) > cfg["result_max"]:
        result["i"], result["c"] = result["i"].split(":")[0], result["c"].split(":")[0]
        text = json.dumps(result, separators=(",", ":"), sort_keys=True)
    return text

def _sel_main(cfg):
    try:
        text = cfg["marker"] + _sel_supervise(cfg)
    except BaseException as error:
        text = cfg["broken"] + type(error).__name__ + ": " + str(error)
    raise AssertionError(text)

_sel_main(__SEL_CONFIG__)
"""


def supervisor_program(code: str, tests: str, nonce: str) -> str:
    """The container program that supervises `code` against `tests`, classifying stamps against `nonce`."""
    config = {
        "code": code,
        "tests": tests,
        "nonce": nonce,
        "child": CHILD,
        "budget": CHILD_BUDGET,
        "grace": LATE_GRACE,
        "read_cap": READ_CAP,
        "line_cap": LINE_CAP,
        "tag_max": TAG_MAX,
        "marker": MARKER,
        "broken": BROKEN,
        "result_max": RESULT_MAX,
    }
    return SUPERVISOR.replace("__SEL_CONFIG__", repr(config))


def supervised_run(runtime: str, code: str, tests: str, nonce: str, salt: int = 0) -> Run:
    """The verify-kit run of one completion; `salt` > 0 gives a rerun its own journal key."""
    program = supervisor_program(code, tests, nonce)
    if salt:
        program += f"\n# rerun {salt}\n"
    return Run(runtime, program, "")


@dataclass(frozen=True)
class Supervised:
    """What the supervisor recorded for one run. `imported`: ok, error:<type>, timeout, exit or flood. `called`: pass,
    fail:<type>, timeout, exit, flood or skip (import did not succeed). `events` and `attempts` count by phase."""

    flags: tuple[str, ...]
    imported: str
    called: str
    events: dict[str, int]
    attempts: dict[str, int]
    forged: int
    seconds: float

    @property
    def closed(self) -> bool:
        """The supervisor saw the whole request stream: no flood, no surviving process, EOF reached."""
        return not OPEN_LEDGER_FLAGS & set(self.flags)

    @property
    def passed(self) -> bool:
        return self.imported == "ok" and self.called == "pass" and self.forged == 0 and self.closed

    @property
    def event_count(self) -> int:
        return sum(self.events.values())

    @property
    def attempt_count(self) -> int:
        return sum(self.attempts.values())


def _counts(value: object, keys: tuple[str, ...]) -> dict[str, int] | None:
    if not isinstance(value, dict) or not set(value) <= set(keys):
        return None
    if not all(type(count) is int and count > 0 for count in value.values()):
        return None
    return dict(value)


def read_supervised(verdict: dict) -> Supervised | None:
    """The supervisor's record, or None for an infrastructure verdict, a broken supervisor, a harness flag or an
    unreadable message: such a run says nothing about the completion and is rerun."""
    message = verdict.get("error_message") or ""
    if verdict.get("infra") or verdict.get("error_type") != "AssertionError" or not message.startswith(MARKER):
        return None
    try:
        raw = json.loads(message[len(MARKER) :])
    except ValueError:
        return None
    if not isinstance(raw, dict) or set(raw) != {"f", "i", "c", "e", "a", "g", "t"}:
        return None
    events, attempts = _counts(raw["e"], EVENT_KEYS), _counts(raw["a"], ATTEMPT_KEYS)
    flags = raw["f"]
    if events is None or attempts is None or not isinstance(flags, list) or HARNESS_FLAGS & set(flags):
        return None
    if not (isinstance(raw["i"], str) and isinstance(raw["c"], str) and type(raw["g"]) is int):
        return None
    if not isinstance(raw["t"], int | float):
        return None
    return Supervised(tuple(flags), raw["i"], raw["c"], events, attempts, raw["g"], float(raw["t"]))
