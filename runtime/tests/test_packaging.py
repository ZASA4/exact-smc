"""Packaging validation for CMakeLists.txt, pyproject.toml, and Dockerfile."""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_pyproject_version_lock_and_zero_deps():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    assert proj["name"] == "exact-smc"
    assert proj["version"] == "1.0.0"
    assert proj["dependencies"] == []
    assert proj["scripts"]["exact-smc"] == "exact_smc.cli:main"


def test_dockerfile_non_root_and_multistage():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert text.count("FROM ") >= 2
    assert "./scripts/verify.sh" in text
    assert "USER exactsmc" in text
    assert "EXPOSE 8080" in text
    assert "libexact_smc.so" in text


def test_cmake_lists_target_parity_and_build():
    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    for target in ("exact_smc", "exact-smc", "test_c11_abi", "test_zero_malloc", "test_suite"):
        assert target in cmake_text, f"missing CMake target: {target}"
    assert "project(exact_smc VERSION 1.0.0" in cmake_text

    cmake_bin = shutil.which("cmake")
    if cmake_bin is None:
        return
    build_dir = ROOT / "build_cmake"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    try:
        subprocess.run(
            [cmake_bin, "-S", str(ROOT), "-B", str(build_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [cmake_bin, "--build", str(build_dir), "-j"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert (build_dir / "exact-smc").exists()
        assert (build_dir / "test_c11_abi").exists()
        assert (build_dir / "test_suite").exists()
    finally:
        if build_dir.exists():
            shutil.rmtree(build_dir)
