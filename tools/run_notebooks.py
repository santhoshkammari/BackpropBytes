"""Execute notebooks the way CI does.

Usage: python tools/run_notebooks.py [PATH ...]     (default: notebooks/)

Each notebook runs top to bottom in a fresh kernel with nbconvert. The first
cell that raises stops the run and this command exits non-zero, so a green run
means every notebook still runs on a clean machine.
"""
import glob, os, subprocess, sys, tempfile

TIMEOUT = int(os.environ.get("NB_TIMEOUT", "600"))


def find(paths):
    files = []
    for path in paths:
        if os.path.isdir(path):
            files += sorted(glob.glob(os.path.join(path, "**", "*.ipynb"), recursive=True))
        elif path.endswith(".ipynb"):
            files.append(path)
        else:
            sys.exit("not a notebook or a folder: %s" % path)
    return files


def main(paths):
    files = find(paths or ["notebooks"])
    if not files:
        sys.exit("no notebooks found")
    with tempfile.TemporaryDirectory() as out:
        for f in files:
            print("running %s" % f, flush=True)
            subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=%d" % TIMEOUT, "--output-dir", out, f], check=True)
    print("%d notebook(s) ran top to bottom" % len(files))


if __name__ == "__main__":
    main(sys.argv[1:])
