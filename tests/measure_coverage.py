"""Build and exercise PerDif with Clang source coverage, then gate production C code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FLOORS = {"lines": 95, "branches": 90, "functions": 100}


def tool(name):
    if shutil.which(name):
        return shutil.which(name)
    if platform.system() == "Darwin":
        return subprocess.check_output(["xcrun", "-f", name], text=True).strip()
    raise SystemExit(f"Cannot find {name}. Put matching Clang and LLVM tools on PATH.")


def collect(build, clang):
    """Use a fresh profile directory. Exclude compiler probes from the measurement."""
    def run(*args):
        subprocess.run(args, cwd=ROOT, check=True, env=env)

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", LLVM_PROFILE_FILE=str(build / "probe-%p.profraw"))
    run("cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_C_COMPILER={clang}",
        # Parallel workers share counters. Lost updates can create spurious branch hits.
        "-DCMAKE_C_FLAGS=-fprofile-instr-generate -fcoverage-mapping -fprofile-update=atomic",
        "-DBUILD_SHARED_LIBS=ON", "-DPERDIF_BUILD_BENCHMARKS=ON", "-DPERDIF_TEST_YAHOO=ON")
    run("cmake", "--build", build, "--parallel", "3")
    raw = build / "profiles"
    raw.mkdir()
    # Each process can load multiple instrumented images (CLI and shared library).
    env["LLVM_PROFILE_FILE"] = str(raw / "%p-%m.profraw")
    run("ctest", "--test-dir", build, "-j", "2", "--output-on-failure", "--no-tests=error")
    run(build / "perdif_benchmark", "128", "8", "16", "3")
    install = build / "relocated"
    run("cmake", "--install", build, "--prefix", build / "initial")
    (build / "initial").rename(install)
    run(install / "bin/perdif_learn", "-help")
    client = build / "client"
    run("cmake", "-S", ROOT / "tests/consumer", "-B", client,
        f"-DCMAKE_PREFIX_PATH={install}", f"-DCMAKE_C_COMPILER={clang}")
    run("cmake", "--build", client, "--parallel", "2")
    run("ctest", "--test-dir", client, "--output-on-failure", "--no-tests=error")
    profile = build / "all.profdata"
    run(tool("llvm-profdata"), "merge", "-sparse", raw, "-o", profile)
    return profile


def measure(build, profile, output):
    lib = "libperdif.dylib" if platform.system() == "Darwin" else "libperdif.so"
    # Include private kernels and inline functions exercised by tests and research tools.
    objects = [build / lib]
    for binary in sorted(build.iterdir()):
        if binary.name.startswith(("test_", "perdif_")) and binary.is_file():
            objects.extend(["-object", binary])
    # Match CMake's recorded spelling, e.g. /tmp vs /private/tmp on macOS.
    cache = (build / "CMakeCache.txt").read_text()
    source = next(Path(line.split("=", 1)[1]) for line in cache.splitlines()
                  if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="))
    options = [*objects, f"-instr-profile={profile}", "--sources", source / "src", source / "cli"]
    cov = tool("llvm-cov")
    subprocess.run([cov, "show", "-format=html", f"-output-dir={output / 'html'}",
                    "-show-branches=count", "-show-instantiations=false", *options], check=True)
    result = subprocess.run([cov, "export", "-summary-only", *options], check=True,
                            text=True, capture_output=True)
    if result.stderr:
        raise SystemExit(result.stderr)
    return json.loads(result.stdout)["data"][0]["files"]


def summarize(files):
    rows = {}
    for entry in files:
        name = Path(entry["filename"]).resolve().relative_to(ROOT).as_posix()
        if name.split("/")[0] not in ("src", "cli") or name in rows:
            raise ValueError(f"Unexpected coverage path {name}")
        rows[name] = {key: [entry["summary"][key][field] for field in ("covered", "count")]
                      for key in FLOORS}
    expected = {f.relative_to(ROOT).as_posix() for base in ("src", "cli")
                for f in (ROOT / base).rglob("*.c")}
    if expected - rows.keys():
        raise ValueError(f"Missing production sources: {sorted(expected - rows.keys())}")
    groups = {}
    for prefix in ("src/", "cli/", ""):
        subset = [row for name, row in rows.items() if name.startswith(prefix)]
        groups[prefix or "total"] = {
            key: [sum(row[key][i] for row in subset) for i in (0, 1)] for key in FLOORS}
    return dict(groups=groups, files=rows)


def check(groups, baseline=None):
    failures = []
    for name in ("src/", "cli/", "total"):
        row = groups[name]
        for key, minimum in FLOORS.items():
            covered, count = row[key]
            if count <= 0 or not 0 <= covered <= count or covered * 100 < minimum * count:
                failures.append(f"{name} {key}: {covered}/{count}, require {minimum}%")
            elif baseline is not None:
                prior, total = baseline[name][key]
                if total <= 0 or not 0 <= prior <= total:
                    raise ValueError(f"Invalid baseline for {name} {key}")
                # A drop greater than 1/200 (0.50 percentage points), before rounding.
                if 200 * (prior * count - covered * total) > total * count:
                    failures.append(f"{name} {key}: {prior}/{total} to {covered}/{count}, "
                                    "drop exceeds 0.50 percentage points")
    return failures


def report(groups):
    lines = ["| Production C | Lines | Branches | Functions |", "| --- | ---: | ---: | ---: |"]
    for name, row in groups.items():
        values = [f"{n}/{d} ({100*n/d:.2f}%)" if d else "missing" for n, d in (row[key] for key in FLOORS)]
        lines.append("| " + " | ".join([name, *values]) + " |")
    return "\n".join(lines) + "\n"


def badge(groups):
    def label(key):
        n, d = groups["total"][key]
        return f"{key} {100*n/d:.2f}%" if d else f"{key} missing"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="232" height="20" role="img">
  <title>Production C coverage, {label("lines")}, {label("branches")}</title>
  <rect width="232" height="20" rx="3" fill="#205e59"/>
  <path d="M116 3v14" stroke="#fff" opacity=".45"/>
  <g font-family="Verdana,DejaVu Sans,sans-serif" font-size="11" text-anchor="middle" fill="#fff">
    <text x="58" y="14">{label("lines")}</text>
    <text x="174" y="14">{label("branches")}</text>
  </g>
</svg>
"""


def fingerprint():
    """Identify the measured code independently of Git status and generated reports."""
    digest = hashlib.sha256()
    files = [ROOT / "CMakeLists.txt", ROOT / "Makefile"]
    for base in ("cli", "src", "include", "tests", "examples", "benchmark", "cmake"):
        files.extend(f for f in (ROOT / base).rglob("*")
                     if f.suffix in (".c", ".h", ".py", ".cmake", ".in") or f.name == "CMakeLists.txt")
    for f in sorted(files):
        digest.update(f.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(f.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build-coverage")
    parser.add_argument("--baseline", type=Path, help="Guard against drops from a matching host snapshot")
    args = parser.parse_args()
    baseline = None
    if args.baseline:
        previous = json.loads(args.baseline.read_text())
        if (previous["system"], previous["machine"]) != (platform.system(), platform.machine()):
            parser.error("Baseline requires the same OS family and architecture")
        baseline = previous["groups"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    clang = tool("clang")
    with tempfile.TemporaryDirectory(prefix="perdif-coverage-") as temp:
        build = Path(temp).resolve()
        profile = collect(build, clang)
        data = summarize(measure(build, profile, output))
    compiler = subprocess.check_output([clang, "--version"], text=True).splitlines()[0]
    data.update(compiler=compiler, system=platform.system(), machine=platform.machine(),
                profile_update="atomic",
                sources_sha256=fingerprint(), floors=FLOORS, counts=["covered", "total"])
    (output / "coverage.json").write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    table = report(data["groups"])
    print(table)
    (output / "summary.md").write_text(table)
    (output / "coverage.svg").write_text(badge(data["groups"]))
    failures = check(data["groups"], baseline)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
