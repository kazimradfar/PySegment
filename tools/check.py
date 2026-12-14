"""One command before every commit or pull request:  python tools/check.py   (--fast skips the slow tests)

Runs the tests and checks the project rules that tests do not cover. Prints OK or exactly what to fix.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = ("Kazim Radfar", "kazim.radfar7@gmail.com")
VERSION_FILES = [('rsw/__init__.py', '^APP_VERSION\\s*=\\s*"([^"]+)"'), ('CITATION.cff', '^version:\\s*"?([0-9.]+)')]          # (file, regex with one group): all must give the same version
NO_GUI_IN = ('rsw', ['__main__.py'])                  # (folder, files allowed to import the user interface)
FAST_SKIP = 'not gui and not integration'              # pytest -k expression for --fast
TRAILER = re.compile(r"^co-authored-by:|^[a-z-]+-session:\s*https?://|generated with \[", re.I | re.M)
problems: list[str] = []
notes: list[str] = []


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def base() -> str:
    return "origin/main" if git("rev-parse", "--verify", "-q", "origin/main") else "main"


def check_setup():
    name, email = git("config", "user.name"), git("config", "user.email")
    if (name, email.lower()) != (OWNER[0], OWNER[1]):
        problems.append(f'commits would be made as "{name} <{email}>": run  git config user.name "{OWNER[0]}"  and  '
                        f'git config user.email "{OWNER[1]}"')
    if git("config", "core.hooksPath") != ".githooks":
        problems.append("the commit guard is off: run  git config core.hooksPath .githooks")


def check_commits():
    for record in git("log", f"{base()}..HEAD", "--format=%h%x00%an%x00%ae%x00%cn%x00%B%x1e").split("\x1e"):
        if not record.strip():
            continue
        sha, an, ae, cn, body = (record.strip().split("\x00") + [""] * 5)[:5]
        if an != OWNER[0] or ae.lower() != OWNER[1] or cn != OWNER[0]:
            problems.append(f"commit {sha} is not in the owner's name ({an} <{ae}>, committed by {cn})")
        if TRAILER.search(body):
            problems.append(f"commit {sha} carries a tool trailer line; reword it")


def check_rules():
    tracked = git("ls-files").splitlines()
    secret = re.compile(r"-----BEGIN (OPENSSH |RSA |EC )?PRIVATE KEY-----|(api|secret)_?key\s*=\s*['\"][A-Za-z0-9_\-]{24,}", re.I)
    for path in tracked:
        p = ROOT / path
        if p.suffix in {".py", ".txt", ".md", ".json", ".yml", ".yaml", ".toml", ".cfg", ".iss", ".spec"} and p.is_file():
            if secret.search(p.read_text(encoding="utf-8", errors="ignore")):
                problems.append(f"{path} looks like it holds a secret key")
        if p.suffix.lower() in {".dcm", ".ima"} or "/patients/" in path.lower():
            problems.append(f"{path}: patient image files never go into the repository (synthetic or public data only)")
    versions = {}
    for path, pattern in VERSION_FILES:
        text = (ROOT / path).read_text(encoding="utf-8") if (ROOT / path).is_file() else ""
        match = re.search(pattern, text, re.M)
        versions[path] = match.group(1) if match else "(not found)"
    if len(set(versions.values())) > 1:
        problems.append("version numbers differ: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    folder, allowed = NO_GUI_IN
    for p in (ROOT / folder).glob("*.py"):
        if p.name not in allowed and re.search(r"^\s*(from|import)\s+(PySide6|pyqtgraph)", p.read_text(encoding="utf-8"), re.M):
            problems.append(f"{p.relative_to(ROOT)} imports the user interface; computing code stays free of it")
    changed = set(git("diff", "--name-only", f"{base()}...HEAD").splitlines()) | set(git("diff", "--name-only").splitlines())
    if any(c.endswith(".py") and "/gui/" in c for c in changed):
        notes.append("a window changed: update the user manual (and its pictures) if it shows it")


def run_tests(fast: bool):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    args = [sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]
    if fast and FAST_SKIP:
        args += ["-k", FAST_SKIP]
    result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    last = lines[-1] if lines else (result.stderr.strip().splitlines() or ["(no output)"])[-1]
    if result.returncode != 0:
        failed = [line for line in lines if line.startswith(("FAILED", "ERROR"))]
        problems.append("tests failed: " + last + "".join(f"\n      {line}" for line in failed[:15]))
    else:
        notes.append("tests: " + last)


def main() -> int:
    fast = "--fast" in sys.argv
    check_setup()
    check_commits()
    check_rules()
    run_tests(fast)
    for note in notes:
        print("  note:", note)
    if problems:
        print("NOT READY:")
        for problem in problems:
            print("  -", problem)
        return 1
    print("OK: ready to commit / open the pull request" + (" (fast: slow tests skipped)" if fast else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
