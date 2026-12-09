#!/usr/bin/env python3
"""
Exhaustive test for share/adapters/chmod.sh (the /chmod/ adapter).

Runs the adapter script directly (no server needed) and checks it against
two independent oracles:
  * Python's stat.filemode()
  * the real `chmod` + `stat -c %A` on a temporary file (Linux only)

Coverage:
  1. number -> string, every mode 0000..7777 (4096), in 4-digit form and
     in every shorter form that the adapter accepts (e.g. 755, 55, 5)
  2. string -> number, every 9-char symbolic string (4096)
  3. round trip: number -> string -> number
  4. the Special/Owner/Group/Public table matches the mode bits
  5. partial strings: every non-empty subset of r,w,x,s,t (31) compared
     with `chmod +<letters>` under umask 022
  6. invalid input is rejected with no stderr noise

Usage:  python3 tests/test-chmod.py [-j JOBS] [--no-real-chmod]
If `grcat` is not installed, a pass-through stub is put on PATH.
"""

import argparse
import itertools
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "share", "adapters", "chmod.sh")
ANSI = re.compile(r"\x1b\[[0-9;]*m")

ENV = dict(os.environ)
_stub_dir = None


def setup_env():
    global _stub_dir
    if shutil.which("grcat") is None:
        _stub_dir = tempfile.mkdtemp(prefix="chmod-test-stub-")
        path = os.path.join(_stub_dir, "grcat")
        with open(path, "w") as f:
            f.write("#!/bin/sh\ncat\n")
        os.chmod(path, 0o755)
        ENV["PATH"] = _stub_dir + os.pathsep + ENV["PATH"]
        print("note: grcat not found, using pass-through stub")


def run(arg):
    p = subprocess.run(["bash", SCRIPT, arg], capture_output=True, text=True, env=ENV)
    return ANSI.sub("", p.stdout), p.stderr


def parse(out):
    """Return (string, number, table) or None if output is not a result."""
    s = re.search(r"Permissions String:\s*(\S+)", out)
    n = re.search(r"Permissions Number:\s*(\S+)", out)
    if not (s and n):
        return None
    table = {}
    for name in ("Setuid", "Setgid", "Sticky bit"):
        m = re.search(rf"^{name}\s+\[(.)\]", out, re.M)
        table[name] = m.group(1) == "X" if m else None
    for row, key in (("Read", "r"), ("Write", "w"), ("Execute", "x")):
        flags = re.findall(rf"{row}\s+\[(.)\]", out)
        table[key] = [f == "X" for f in flags]
    return s.group(1), n.group(1), table


def oracle_string(mode):
    return stat.filemode(stat.S_IFREG | mode)[1:]


def expected_table(mode):
    return {
        "Setuid": bool(mode & 0o4000),
        "Setgid": bool(mode & 0o2000),
        "Sticky bit": bool(mode & 0o1000),
        "r": [bool(mode & b) for b in (0o400, 0o040, 0o004)],
        "w": [bool(mode & b) for b in (0o200, 0o020, 0o002)],
        "x": [bool(mode & b) for b in (0o100, 0o010, 0o001)],
    }


def real_chmod_string(path, mode):
    os.chmod(path, mode)
    return subprocess.run(["stat", "-c", "%A", path], capture_output=True,
                          text=True).stdout.strip()[1:]


class Results:
    def __init__(self):
        self.total = 0
        self.fails = []

    def check(self, ok, msg):
        self.total += 1
        if not ok:
            self.fails.append(msg)


def test_number_to_string(res, pool, use_real):
    cases = []
    for mode in range(0o10000):
        full = "%04o" % mode
        # 4-digit form plus every shorter form with the same value (755, 05, 5 ...)
        forms = {full} | {full[-k:] for k in (1, 2, 3) if int(full[-k:], 8) == mode}
        for f in sorted(forms):
            cases.append((mode, f))

    real = {}
    if use_real:
        with tempfile.NamedTemporaryFile() as tmp:
            for mode in range(0o10000):
                real[mode] = real_chmod_string(tmp.name, mode)

    outputs = pool.map(lambda c: (c, run(c[1])), cases)
    for (mode, arg), (out, err) in outputs:
        exp = oracle_string(mode)
        r = parse(out)
        res.check(r is not None, f"num->str {arg}: no result ({out.strip()!r})")
        if r is None:
            continue
        s, n, table = r
        res.check(not err, f"num->str {arg}: stderr {err.strip()!r}")
        res.check(s == exp, f"num->str {arg}: got {s}, want {exp}")
        if use_real:
            res.check(s == real[mode], f"num->str {arg}: got {s}, real chmod {real[mode]}")
        res.check(n == "%04o" % mode, f"num->str {arg}: number shown {n}, want {mode:04o}")
        res.check(table == expected_table(mode), f"num->str {arg}: table mismatch {table}")


def test_string_to_number(res, pool):
    cases = [(mode, oracle_string(mode)) for mode in range(0o10000)]
    outputs = pool.map(lambda c: (c, run(c[1])), cases)
    roundtrip = []
    for (mode, arg), (out, err) in outputs:
        r = parse(out)
        res.check(r is not None, f"str->num {arg}: no result ({out.strip()!r})")
        if r is None:
            continue
        s, n, table = r
        res.check(not err, f"str->num {arg}: stderr {err.strip()!r}")
        res.check(s == arg, f"str->num {arg}: string echoed as {s}")
        try:
            got = int(n, 8)
        except ValueError:
            got = None
        res.check(got == mode, f"str->num {arg}: got {n}, want {mode:o}")
        res.check(table == expected_table(mode), f"str->num {arg}: table mismatch {table}")
        if got is not None:
            roundtrip.append((mode, n))
    # round trip: feed the number back in
    for (mode, n), (out, _) in zip(roundtrip, pool.map(lambda c: run(c[1]), roundtrip)):
        r = parse(out)
        res.check(r is not None and r[0] == oracle_string(mode),
                  f"roundtrip {n}: got {r and r[0]}, want {oracle_string(mode)}")


def test_partial(res, pool, use_real):
    letters = "rwxst"
    cases = ["".join(c) for k in range(1, 6) for c in itertools.combinations(letters, k)]
    # order and duplicates must not matter
    cases += ["xr", "tsxwr", "rrr", "xx"]

    def chmod_plus(sym):
        # chmod +<sym> starting from 0, umask 022
        with tempfile.NamedTemporaryFile() as tmp:
            os.chmod(tmp.name, 0)
            subprocess.run(["sh", "-c", f'umask 022; chmod +{sym} "$1"', "sh", tmp.name],
                           check=True)
            return stat.S_IMODE(os.stat(tmp.name).st_mode)

    def model(sym):
        m = 0
        if "r" in sym: m |= 0o444
        if "w" in sym: m |= 0o200
        if "x" in sym: m |= 0o111
        if "s" in sym: m |= 0o6000
        if "t" in sym: m |= 0o1000
        return m

    for arg, (out, err) in zip(cases, pool.map(run, cases)):
        r = parse(out)
        res.check(r is not None, f"partial {arg}: no result ({out.strip()!r})")
        if r is None:
            continue
        s, n, table = r
        want = chmod_plus(arg) if use_real else model(arg)
        res.check(not err, f"partial {arg}: stderr {err.strip()!r}")
        res.check(int(n, 8) == want, f"partial {arg}: got {n}, want {want:04o}")
        res.check(s == oracle_string(want), f"partial {arg}: got {s}, want {oracle_string(want)}")
        res.check(table == expected_table(want), f"partial {arg}: table mismatch {table}")


def test_invalid(res, pool):
    cases = [
        "8", "9", "08", "0800", "7778", "12345", "00000",
        "-1", "-755", "-", "--",
        "rwxrwxr-", "rwxrwxrwx-",          # wrong length with "-"
        "rwxrwxrws", "rwtrwxrwx", "rwxrwtrwx",  # special in wrong slot
        "wrxrwxrwx", "xwrrwxrwx", "r-x-r-x--",  # wrong letter order
        "abc", "RWX", "rwX", "",
    ]
    for arg, (out, err) in zip(cases, pool.map(run, cases)):
        res.check(parse(out) is None, f"invalid {arg!r}: accepted -> {out.strip()!r}")
        res.check("Invalid permissions string" in out, f"invalid {arg!r}: no error message")
        res.check(not err, f"invalid {arg!r}: stderr {err.strip()!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--no-real-chmod", action="store_true",
                    help="do not compare with real chmod/stat (e.g. on macOS)")
    args = ap.parse_args()
    use_real = not args.no_real_chmod and sys.platform.startswith("linux")

    setup_env()
    res = Results()
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            for name, fn in (
                ("number -> string", lambda: test_number_to_string(res, pool, use_real)),
                ("string -> number", lambda: test_string_to_number(res, pool)),
                ("partial strings", lambda: test_partial(res, pool, use_real)),
                ("invalid input", lambda: test_invalid(res, pool)),
            ):
                before = len(res.fails)
                fn()
                print(f"{name}: {len(res.fails) - before} failures")
    finally:
        if _stub_dir:
            shutil.rmtree(_stub_dir, ignore_errors=True)

    print(f"\n{res.total} checks, {len(res.fails)} failed")
    for f in res.fails[:50]:
        print("  FAIL", f)
    if len(res.fails) > 50:
        print(f"  ... and {len(res.fails) - 50} more")
    sys.exit(1 if res.fails else 0)


if __name__ == "__main__":
    main()
