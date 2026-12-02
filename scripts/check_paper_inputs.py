#!/usr/bin/env python
"""Final check of scripts/reproduce_all.sh: did the paper build read only files this run wrote?

Reads the strace logs of the run (OUT/trace/strace_*.log: execve, clone/fork, open/openat and rename, with
epoch timestamps; one log per invocation, so a --from resume adds one).  Every process is tagged with the
paper-build generator it descends from: the four figure scripts, prism_fixes3_report_tables.py,
make_tables_framec.py, make_table_demographics.py, make_numbers_tex.py, and the copies
into PRISM_FIXES_RESULTS (cp, and the pd.concat of the store-231 metrics).

A read is checked when the file lies inside OUT once symlinks are resolved (results/ copied from F and V,
PRISM_FIXES_RESULTS, paper/, sepsis rows; OUT/build and OUT/trace excepted).  Inputs linked into F, V or the
frozen root resolve outside OUT and are listed, not checked.  A checked read passes only if this run
opened the file for writing (or renamed a file onto it) after OUT/.start and before the read, so a file
read while it was still the copy shadow() took, and rewritten only later, fails too.  A copy is traced to
its source by the same rule: the copier's read of the source is itself a checked read.

Fails (exit 1) on:  a generator read with no earlier write in this run;  a generator read of a file in the
checkout that git does not track;  a generator read of the main checkout ~/MGB-main.
Writes OUT/paper_inputs.txt (every generator read and its verdict) and OUT/stale_reads.txt (reads by any
other step of a file inside OUT that this run had not written yet: analyses that consumed copied results).

Usage: python scripts/check_paper_inputs.py OUT REPO
"""
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

OUT, REPO = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
START = (OUT / ".start").stat().st_mtime
MAIN = Path.home() / "MGB-main"
GENERATORS = ["fig_calibration_framec.py", "fig_enrichment_tradeoff_framec.py", "fig_horizon_curves_framec.py",
              "fig_cfm_paired_framec.py", "prism_fixes3_report_tables.py", "make_tables_framec.py",
              "make_table_demographics.py", "make_numbers_tex.py"]
PFR = str(OUT / "PRISM_FIXES_RESULTS")
NOT_CHECKED = (OUT / "build", OUT / "trace")
# the markers the job scripts wait on, copied from V before the run
SETUP_FILES = {OUT / "V" / "fixes3_fullview.log", OUT / "V" / "fixes3_extras.log", OUT / ".start"}

LINE = re.compile(r"^(\d+) ([\d.]+) (.*)$")
CALL = re.compile(r"^(open|openat)\((?:AT_FDCWD|\d+), \"((?:[^\"\\]|\\.)*)\", ([A-Z_|]+)")
RENAME = re.compile(r"^rename(?:at2?)?\((?:(?:AT_FDCWD|\d+), )?\"(?:[^\"\\]|\\.)*\", (?:(?:AT_FDCWD|\d+), )?\"((?:[^\"\\]|\\.)*)\"")
EXECVE = re.compile(r"^execve\(\"[^\"]*\", \[(.*)\], 0x[0-9a-f]+ ")
RET = re.compile(r"= (-?\d+)(?: [A-Z]+)?(?: \(.*\))?$")


def tag_of(argv: str, current: str | None) -> str | None:
    for g in GENERATORS:
        if g in argv:
            return g
    if argv.startswith('"cp"') and PFR in argv:
        return "cp -> PRISM_FIXES_RESULTS"
    if "pd.concat" in argv and "fixes3_store231_metrics.csv" in argv:
        return "concat -> fixes3_store231_metrics.csv"
    return current


def events():
    """(time, pid, kind, payload) from every log, in time order; unfinished calls are joined to their resumption."""
    out = []
    for log in sorted((OUT / "trace").glob("strace_*.log")):
        pending = {}
        with open(log, errors="replace") as fh:
            for raw in fh:
                m = LINE.match(raw.rstrip("\n"))
                if not m:
                    continue
                pid, t, rest = int(m.group(1)), float(m.group(2)), m.group(3)
                if rest.endswith("<unfinished ...>"):
                    pending[pid] = (t, rest[: -len("<unfinished ...>")].rstrip())
                    continue
                if rest.startswith("<... "):
                    if pid not in pending:
                        continue
                    t0, head = pending.pop(pid)
                    rest = head + rest[rest.index("resumed>") + len("resumed>"):]
                    t = t0
                r = RET.search(rest)
                if not r:
                    continue
                ret = int(r.group(1))
                if rest.startswith(("clone", "fork", "vfork")) and ret > 0:
                    out.append((t, pid, "clone", ret))
                elif rest.startswith("execve(") and ret == 0:
                    e = EXECVE.match(rest)
                    out.append((t, pid, "exec", e.group(1) if e else ""))
                elif rest.startswith(("open(", "openat(")) and ret >= 0:
                    c = CALL.match(rest)
                    if c and "O_DIRECTORY" not in c.group(3):
                        kind = "write" if re.search(r"O_WRONLY|O_RDWR|O_CREAT|O_TRUNC", c.group(3)) else "read"
                        out.append((t, pid, kind, c.group(2)))
                elif rest.startswith("rename") and ret == 0:
                    c = RENAME.match(rest)
                    if c:
                        out.append((t, pid, "write", c.group(1)))
    out.sort(key=lambda e: e[0])
    return out


def resolve(p: str) -> Path | None:
    if not p.startswith("/"):
        return None
    try:
        return Path(os.path.realpath(p))
    except OSError:
        return Path(p)


tracked = set(subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True).stdout.split())
tag: dict[int, str | None] = {}
written: dict[Path, list[float]] = defaultdict(list)
gen_reads, stale, relative = [], [], defaultdict(int)
for t, pid, kind, x in events():
    if kind == "clone":
        tag[x] = tag.get(pid)
        continue
    if kind == "exec":
        tag[pid] = tag_of(x, tag.get(pid))
        continue
    q = resolve(x)
    if q is None:
        if tag.get(pid) and kind == "read":
            relative[tag[pid]] += 1
        continue
    if kind == "write":
        written[q].append(t)
        continue
    g = tag.get(pid)
    inside = q.is_relative_to(OUT) and not any(q.is_relative_to(d) for d in NOT_CHECKED) and q not in SETUP_FILES
    fresh = any(START < w <= t for w in written.get(q, ()))
    if g:
        if inside:
            verdict = "ok (written in this run before the read)" if fresh else "FAIL: not written in this run before this read"
        elif q.is_relative_to(MAIN) and not q.is_relative_to(REPO):
            verdict = "FAIL: read from the main checkout ~/MGB-main"
        elif q.is_relative_to(REPO):
            rel = str(q.relative_to(REPO))
            if q.suffix in (".py", ".pyc") or "__pycache__" in rel:
                continue
            verdict = "ok (tracked)" if rel in tracked else "FAIL: not tracked by git"
        elif str(q).startswith(("/data/nguyenha/miniforge3", "/usr/", "/etc/", "/proc/", "/sys/", "/dev/", "/tmp/", "/var/", "/home/nguyenha/.")):
            continue
        else:
            verdict = "input (outside OUT)"
        gen_reads.append((g, x, q, verdict))
    elif inside and not fresh and "/logs/" not in str(q) and q.suffix != ".log":
        stale.append((x, q))

seen, lines, fails = set(), [], 0
for g, x, q, v in gen_reads:
    key = (g, str(q), v)
    if key in seen:
        continue
    seen.add(key)
    fails += v.startswith("FAIL")
    shown = str(q.relative_to(OUT)) if q.is_relative_to(OUT) else str(q)
    lines.append(f"{v:<48} {shown}   [{g}]" + (f"   (opened as {x})" if str(q) != x else ""))
(OUT / "paper_inputs.txt").write_text("\n".join(sorted(lines)) + "\n")
st = sorted({str(q.relative_to(OUT)) for _, q in stale})
(OUT / "stale_reads.txt").write_text("\n".join(st) + ("\n" if st else ""))
found = {g for g, *_ in gen_reads}
print(f"check_paper_inputs: {len(lines)} distinct generator reads, {fails} FAIL; generators traced: {len(found)} "
      f"({', '.join(sorted(found))}); OUT/paper_inputs.txt")
missing = [g for g in GENERATORS if g not in found]
if missing:
    print(f"check_paper_inputs: FAIL: no trace of {', '.join(missing)}")
    fails += len(missing)
for g, n in relative.items():
    print(f"check_paper_inputs: {n} relative-path reads by {g} not checked")
print(f"check_paper_inputs: {len(st)} files inside OUT read by other steps before this run wrote them (OUT/stale_reads.txt)")
for line in sorted(lines):
    if line.startswith("FAIL"):
        print("  " + line)
sys.exit(1 if fails else 0)
