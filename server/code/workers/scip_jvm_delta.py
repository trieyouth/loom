"""JVM compiler-tier deltas per merge.

Java's fast tier binds calls heuristically and Scala has no lane at all, so
exact callers and change impact need the compiler tier. An entry whose
`scip_producer` is "jvm" runs `run_jvm_delta.sh` in DELTA_OUT mode whenever
`git_head` moves past `scip_commit_jvm`: the harness runs scip-java per Maven
module and the SemanticDB converter for the Scala of the same build, merges
them into one index, and writes one delta — no upload, no watermark read.
This worker applies the delta in process. One batch per pass means the
watermark advances only when the whole window applied; a producer failure
fails the pass and leaves the watermark where it was.

`runs_repo_code=True`: the harness runs the repository's own Maven build
plugins, which is exactly what the flag gates. Houses without java, mvn or
scip-java skip cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from server.code.app.index.compiler_tier import (
    checkout_fetch_args,
    compiler_target,
    git,
    gone_documents,
    harness_failure,
    open_tier_delta,
    refusal_held,
    resolve_checkout,
    run_harness,
    run_tier,
)
from server.code.app.index.gitrepo import git_config_env
from server.code.app.index.sandbox import tool_mounts
from server.core.paths import SCIP_HARNESS_DIR
from server.settings import settings

if TYPE_CHECKING:
    from server.code.domain.index.repos import RepoConfig
    from server.code.store.index import CodeRepo

logger = logging.getLogger("loom.workers.code_scip_jvm_delta")

_HARNESS = SCIP_HARNESS_DIR / "run_jvm_delta.sh"
PRODUCER = "jvm"
WATERMARK = "scip_commit_jvm"


@dataclass
class CodeScipJvmDeltaResult:
    repos_checked: int = 0
    deltas_applied: int = 0
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


async def run_pass() -> CodeScipJvmDeltaResult:
    return await run_tier(
        "code_scip_jvm_delta",
        PRODUCER,
        WATERMARK,
        CodeScipJvmDeltaResult(),
        _run_repo,
        gc_checkout=True,
        runs_repo_code=True,
    )


def _which(name: str, extra_dir: str) -> bool:
    p = Path(name)
    if p.is_absolute():
        return p.exists()
    dirs = ([extra_dir] if extra_dir else []) + os.environ.get("PATH", "").split(os.pathsep)
    return any((Path(d) / name).exists() for d in dirs if d)


def _resolve_paths(cfg: RepoConfig) -> tuple[Path, Path, str | None]:
    """(checkout, bare clone, missing), including the toolchain."""
    checkout, bare, missing = resolve_checkout(cfg, PRODUCER)
    if missing:
        return checkout, bare, missing
    bin_dir = settings.code_scip_jvm_bin_dir
    for name in ("java", "mvn", settings.code_scip_java_path):
        if not _which(name, bin_dir):
            return checkout, bare, f"{name} not found (code_scip_jvm_bin_dir={bin_dir})"
    return checkout, bare, None


async def _run_repo(repo: CodeRepo, cfg: RepoConfig, result: CodeScipJvmDeltaResult) -> None:
    target = await compiler_target(repo, cfg)
    if not target:
        result.skipped.append(f"{cfg.namespace}: git_head not seeded")
        return
    scip_commit = await repo.get_state(cfg.org, cfg.namespace, WATERMARK) or ""
    if target == scip_commit or await refusal_held(
        repo, cfg, WATERMARK, scip_commit, target, result, {}
    ):
        return  # compiler tier is current, or its delta at target was refused
    checkout, bare, missing = await asyncio.to_thread(_resolve_paths, cfg)
    if missing:
        result.skipped.append(f"{cfg.namespace}: {missing}")
        return
    await git(checkout, *checkout_fetch_args(bare, target), local_remote=bare)
    await git(checkout, "checkout", "--force", target)
    with tempfile.TemporaryDirectory(prefix="scip_jvm_delta_") as tmp:
        delta_path = Path(tmp) / "delta.json"
        await _run_harness(checkout, scip_commit or "--full", target, delta_path, cfg)
        try:
            delta = await open_tier_delta(repo, cfg, WATERMARK, scip_commit, target, delta_path, {})
        except FileNotFoundError:
            # the harness exits 0 with no delta when the window has nothing
            # to apply; it owns the decision, the worker advances the watermark
            logger.info("code_scip_jvm_delta: %s no JVM changes in window", cfg.namespace)
            await repo.set_state(cfg.org, cfg.namespace, WATERMARK, target)
            return
        from server.code.app.index.scip_delta import apply_delta

        if not scip_commit:
            # a full run sees the whole tree; rows the new index no longer
            # emits are gone and must be retired
            delta.deleted_files = gone_documents(
                await repo.live_scip_paths(cfg.org, cfg.namespace),
                delta,
                PRODUCER,
            )
        stats = await apply_delta(repo, cfg.org, cfg.namespace, delta)
    await repo.set_state(cfg.org, cfg.namespace, WATERMARK, target)
    result.deltas_applied += 1
    logger.info(
        "code_scip_jvm_delta: %s %s..%s applied %s",
        cfg.namespace,
        (scip_commit or "full")[:8],
        target[:8],
        stats.model_dump(),
    )


def _make_cache_dirs(cfg: RepoConfig) -> list[Path]:
    """One m2 repository per entry beneath the configured root — a shared
    cache would let one repository's build reuse another's artifacts."""
    root = Path(settings.code_scip_jvm_m2_dir).absolute() / cfg.org / cfg.namespace
    root.mkdir(parents=True, exist_ok=True)
    return [root]


def _harness_env(cfg: RepoConfig, delta_path: Path, cache: Path) -> dict[str, str]:
    """The harness's environment. No writer credential — the harness
    scrubs it from every build command; the worker's env must not reintroduce
    it. PYTHON is the server's venv: the converter needs protobuf."""
    env = {
        **git_config_env(),
        "PATH": f"{settings.code_scip_jvm_bin_dir}:/usr/local/bin:/usr/bin:/bin",
        "PYTHON": sys.executable,
        "DELTA_OUT": str(delta_path),
        "SCIP_JAVA": settings.code_scip_java_path,
        "MAVEN": "mvn",
        "MAVEN_OPTS": f"-Dmaven.repo.local={cache}",
        "HOME": str(Path.home()),
    }
    return env


async def _run_harness(
    checkout: Path, base: str, head: str, delta_path: Path, cfg: "RepoConfig"
) -> None:
    """`run_jvm_delta.sh` in DELTA_OUT mode: index, convert, write the JSON
    delta — no upload, no watermark read (the worker owns both)."""
    env = await asyncio.to_thread(_harness_env, cfg, delta_path, _make_cache_dirs(cfg)[0])
    cache = Path(env["MAVEN_OPTS"].split("=", 1)[1])
    returncode, out = await run_harness(
        _HARNESS,
        checkout,
        [base, head],
        env,
        out_dir=delta_path.parent,
        timeout_s=settings.code_scip_jvm_delta_timeout_seconds,
        writable=[cache],
        readonly=tool_mounts(Path(settings.code_scip_jvm_bin_dir))
        if settings.code_scip_jvm_bin_dir
        else (),
    )
    if returncode != 0:
        raise harness_failure(returncode, out[-2000:])


__all__ = ["PRODUCER", "WATERMARK", "CodeScipJvmDeltaResult", "run_pass"]
