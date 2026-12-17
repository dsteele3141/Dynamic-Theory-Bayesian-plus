"""Write MANIFEST.txt: every file in code/ with its SHA-256 and the number of checks its last run
passed (Sage: lines in results/<name>.out.txt that start with [PASS]; Lean: "compiled" when the
compile reported no diagnostics). Run from the repository root after run_all.sh:
    python3 make_manifest.py"""
import hashlib, pathlib, re

root = pathlib.Path(__file__).resolve().parent
rows, total = [], 0
for f in sorted((root / "code").rglob("*")):
    if f.suffix not in {".sage", ".lean"}:
        continue
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    out = root / "results" / (f.name + ".out.txt")
    if not out.exists():
        checks, status = "-", "no output"
    else:
        text = out.read_text(errors="replace")
        if f.suffix == ".lean":
            checks = "-"
            if f.stem == "AxiomCheck":
                status = "passed" if "RESULT: PASS" in text else "FAILED"
            else:
                status = "compiled" if not re.search(r"error|warning|sorry", text) else "FAILED"
        else:
            n = sum(1 for l in text.splitlines() if re.match(r"\s*\[PASS\]", l))
            total += n
            checks = str(n)
            status = "passed" if "All checks passed" in text and "[FAIL]" not in text else "FAILED"
    rows.append(f"{f.relative_to(root).as_posix():48s} {checks:>4s}  {status:9s} {sha}")

header = ("# file                                           checks status    sha256\n"
          f"# {len(rows)} files, {total} Sage checks\n")
(root / "MANIFEST.txt").write_text(header + "\n".join(rows) + "\n")
print(f"MANIFEST.txt: {len(rows)} files, {total} Sage checks")
