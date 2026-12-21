"""Run the Python code blocks that are marked runnable.

Usage: python tools/check_code.py [FILE_OR_DIR ...] [--timeout SECONDS] [--jobs N]

Every ```python block in content/pages and content/book is a teaching snippet.
Most are fragments that only make sense in the text around them, so they are
illustrative and are not executed. A block is runnable when its fence says so:

    ```{.python .run}
    print("this must actually work")
    ```

(The brace form is what Python-Markdown renders as a Python block with the
`run` class on the <pre>; ```python run would show up as plain text.)

A runnable block runs alone, in a fresh temporary directory, with a clean
environment and a timeout. It must not need the network, files from the repo,
or any package outside tools/requirements-code.txt. Failures are printed as
file:line plus the tail of the traceback. Exit code 1 if any block fails.
"""
import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tempfile

OPEN = re.compile(r"^(\s*)(`{3,}|~{3,})([^\n]*)$")
DEPENDENCIES = "tools/requirements-code.txt"


def python_blocks(path):
    """Yield (line number, info words, code) for each fenced block in a markdown file."""
    lines = open(path, encoding="utf-8").read().split("\n")
    i = 0
    while i < len(lines):
        m = OPEN.match(lines[i])
        if not m:
            i += 1
            continue
        fence, info, start = m.group(2), m.group(3).strip(), i
        close = re.compile(r"^\s*" + re.escape(fence[0]) + "{%d,}\\s*$" % len(fence))
        i += 1
        body = []
        while i < len(lines) and not close.match(lines[i]):
            body.append(lines[i])
            i += 1
        i += 1
        words = [w.strip("{}").lstrip(".") for w in info.split()]
        if words and words[0] in ("python", "python3", "py"):
            yield start + 2, words[1:], "\n".join(body)


def is_runnable(words):
    return "run" in (w.lower() for w in words)


def sources(args):
    for a in args or ["content/pages", "content/book"]:
        if os.path.isdir(a):
            for d, _, files in sorted(os.walk(a)):
                for f in sorted(files):
                    if f.endswith(".md"):
                        yield os.path.join(d, f)
        else:
            yield a


def run_one(job, timeout):
    path, line, code = job
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": tmp,
            "TMPDIR": tmp,
            "LANG": "C.UTF-8",
            "MPLBACKEND": "Agg",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.Popen(
            [sys.executable, "-E", "-c", code],
            cwd=tmp, env=env, text=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            proc.communicate()
            return path, line, f"timed out after {timeout}s"
        if proc.returncode == 0:
            return None
        tail = [ln for ln in (err or "").strip().splitlines() if ln.strip()][-4:]
        return path, line, "\n    ".join(tail) or f"exit code {proc.returncode}"


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*", help="files or folders (default: content/pages content/book)")
    ap.add_argument("--timeout", type=float, default=60, help="seconds per block (default 60)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="blocks in parallel")
    args = ap.parse_args(argv)

    files, jobs = list(sources(args.paths)), []
    for f in files:
        for line, words, code in python_blocks(f):
            if is_runnable(words):
                jobs.append((f, line, code))
    if not jobs:
        print("no runnable blocks (mark one ```{.python .run})")
        return 0

    failures = []
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(lambda job: run_one(job, args.timeout), jobs):
            if result:
                failures.append(result)
    for path, line, err in failures:
        print(f"{path}:{line}: {err}")
    print(f"ran {len(jobs)} runnable blocks in {len(files)} files, {len(failures)} failed")
    if failures:
        print(f"install the same packages as CI: pip install -r {DEPENDENCIES}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
