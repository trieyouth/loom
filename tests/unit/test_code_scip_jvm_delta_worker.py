"""The JVM compiler-tier worker — only `jvm` producers, watermark
`scip_commit_jvm`, one pass over the build root, one delta applied in process;
a missing toolchain skips, a refused delta holds the watermark, a full run
retires documents the new index no longer emits, a harness that writes no
delta advances the watermark without applying, and a harness failure leaves
the watermark untouched."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from server.code.workers import scip_jvm_delta as w
from tests.unit.code_fixtures import repo_config


def _Cfg(**kw: Any) -> Any:
    return repo_config(
        **{
            "org": "org",
            "namespace": "code-jvm",
            "scip_producer": "jvm",
            **kw,
        }
    )


def _Other() -> Any:
    return _Cfg(namespace="code-x", scip_producer="python")


def _repo(git_head: str, scip_commit_jvm: str) -> AsyncMock:
    repo = AsyncMock()

    async def get_state(org, ns, key):
        return {"git_head": git_head, "scip_commit_jvm": scip_commit_jvm}.get(key, "")

    repo.get_state.side_effect = get_state
    return repo


def _patched(repo, cfgs):
    return (
        patch("server.code.store.index.CodeRepo", return_value=repo),
        patch("server.code.domain.index.repos.configured_repos", return_value=cfgs),
    )


def _host(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    bare = tmp_path / "repo.git"
    bare.mkdir()
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "java").write_text("")
    (tools / "mvn").write_text("")
    (tools / "scip-java").write_text("")
    monkeypatch.setenv("PATH", str(tools))  # only the stub toolchain is visible
    m2 = tmp_path / "m2"
    # resolve_checkout's own git operations are covered by the compiler-tier
    # tests; these tests stub it so the empty fixture dirs need no git history
    monkeypatch.setattr(
        w, "resolve_checkout", lambda cfg, producer: (checkout, bare, None)
    )
    monkeypatch.setattr(w.settings, "code_scip_checkout_dir", str(checkout))
    monkeypatch.setattr(w.settings, "code_git_dir", str(bare))
    monkeypatch.setattr(w.settings, "code_scip_jvm_bin_dir", str(tools))
    monkeypatch.setattr(w.settings, "code_scip_java_path", "scip-java")
    monkeypatch.setattr(w.settings, "code_scip_jvm_m2_dir", str(m2))
    return checkout, bare


def _delta(head: str, paths: list[str]) -> dict:
    return {
        "delta_version": 1,
        "commit": head,
        "base": "",
        "files": [
            {
                "path": p,
                "deleted": False,
                "symbols": [{"qualified_name": f"{p}::F", "name": "F", "kind": "function"}],
                "edges": [],
            }
            for p in paths
        ],
        "deleted_files": [],
    }


@pytest.mark.asyncio
async def test_only_jvm_producers_are_checked_and_a_current_tier_is_a_noop():
    repo = _repo("a" * 40, "a" * 40)
    p1, p2 = _patched(repo, [_Other(), _Cfg()])
    with p1, p2:
        res = await w.run_pass()
    assert res.repos_checked == 1 and res.deltas_applied == 0
    assert not res.errors and not res.skipped


@pytest.mark.asyncio
async def test_missing_toolchain_skips_with_the_reason(monkeypatch, tmp_path: Path):
    checkout, bare = _host(monkeypatch, tmp_path)
    (tmp_path / "bin" / "mvn").unlink()
    repo = _repo("a" * 40, "")
    p1, p2 = _patched(repo, [_Cfg()])
    with p1, p2:
        res = await w.run_pass()
    assert res.skipped and "mvn not found" in res.skipped[0]
    repo.set_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_delta_holds_the_watermark(monkeypatch, tmp_path: Path):
    checkout, bare = _host(monkeypatch, tmp_path)
    repo = _repo("b" * 40, "a" * 40)

    async def fake_git(cwd, *args, **kw):
        return None

    async def _refused(*args, **kw):
        return True

    monkeypatch.setattr(w, "git", fake_git)
    monkeypatch.setattr(w, "refusal_held", _refused)
    p1, p2 = _patched(repo, [_Cfg()])
    with p1, p2:
        res = await w.run_pass()
    assert res.repos_checked == 1 and res.deltas_applied == 0
    repo.set_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_window_applies_one_delta_and_advances_the_watermark(monkeypatch, tmp_path):
    checkout, bare = _host(monkeypatch, tmp_path)
    git_calls: list[tuple[str, ...]] = []

    async def fake_git(cwd, *args, **kw):
        git_calls.append(args)

    harness_calls: list[tuple[str, str]] = []

    async def fake_harness(co, base, head, delta_path, cfg):
        harness_calls.append((base, head))
        delta_path.write_text(json.dumps(_delta(head, ["src/a.java"])))
        return "done"

    monkeypatch.setattr(w, "git", fake_git)
    monkeypatch.setattr(w, "_run_harness", fake_harness)
    applied: list[str] = []

    async def fake_apply(repo, org, ns, delta):
        applied.extend(delta.paths)
        from server.code.app.index.scip_delta import ScipApplyStats

        return ScipApplyStats(files=1, symbols_new=1)

    monkeypatch.setattr("server.code.app.index.scip_delta.apply_delta", fake_apply)
    repo = _repo("b" * 40, "a" * 40)
    p1, p2 = _patched(repo, [_Cfg()])
    with p1, p2:
        res = await w.run_pass()
    assert res.deltas_applied == 1 and not res.errors, res.errors
    assert harness_calls == [("a" * 40, "b" * 40)]
    assert git_calls[1] == ("checkout", "--force", "b" * 40)
    assert applied == ["src/a.java"]
    repo.set_state.assert_any_await("org", "code-jvm", "scip_commit_jvm", "b" * 40)


@pytest.mark.asyncio
async def test_a_harness_with_no_delta_advances_without_applying(monkeypatch, tmp_path):
    checkout, bare = _host(monkeypatch, tmp_path)

    async def fake_git(cwd, *args, **kw):
        return None

    async def fake_harness(co, base, head, delta_path, cfg):
        return "no jvm source changes"  # exits 0, writes no delta

    monkeypatch.setattr(w, "git", fake_git)
    monkeypatch.setattr(w, "_run_harness", fake_harness)
    repo = _repo("b" * 40, "a" * 40)
    p1, p2 = _patched(repo, [_Cfg()])
    with p1, p2:
        res = await w.run_pass()
    assert res.deltas_applied == 0 and not res.errors, res.errors
    repo.set_state.assert_any_await("org", "code-jvm", "scip_commit_jvm", "b" * 40)


@pytest.mark.asyncio
async def test_a_harness_failure_leaves_the_watermark_untouched(monkeypatch, tmp_path):
    checkout, bare = _host(monkeypatch, tmp_path)

    async def fake_git(cwd, *args, **kw):
        return None

    async def fake_harness(co, base, head, delta_path, cfg):
        raise RuntimeError("harness failed: a module's producer failed")

    monkeypatch.setattr(w, "git", fake_git)
    monkeypatch.setattr(w, "_run_harness", fake_harness)
    repo = _repo("b" * 40, "a" * 40)
    p1, p2 = _patched(repo, [_Cfg()])
    with p1, p2:
        res = await w.run_pass()
    assert res.deltas_applied == 0 and res.errors
    assert not any(
        call.args[:4] == ("org", "code-jvm", w.WATERMARK, "b" * 40)
        for call in repo.set_state.await_args_list
    )


@pytest.mark.asyncio
async def test_a_full_run_retires_rows_the_new_index_no_longer_emits(monkeypatch, tmp_path):
    checkout, bare = _host(monkeypatch, tmp_path)

    async def fake_git(cwd, *args, **kw):
        return None

    async def fake_harness(co, base, head, delta_path, cfg):
        delta_path.write_text(json.dumps(_delta(head, ["src/a.java"])))
        return "done"

    monkeypatch.setattr(w, "git", fake_git)
    monkeypatch.setattr(w, "_run_harness", fake_harness)
    retired_calls: list[tuple] = []

    def fake_retired(*args):
        retired_calls.append(args)
        return ["src/gone.java"]

    monkeypatch.setattr(w, "gone_documents", fake_retired)

    async def fake_apply(repo, org, ns, delta):
        assert delta.deleted_files == ["src/gone.java"]
        from server.code.app.index.scip_delta import ScipApplyStats

        return ScipApplyStats(files=1, symbols_new=1)

    monkeypatch.setattr("server.code.app.index.scip_delta.apply_delta", fake_apply)
    repo = _repo("b" * 40, "")
    repo.live_scip_paths = AsyncMock(return_value=["src/a.java", "src/gone.java"])
    p1, p2 = _patched(repo, [_Cfg()])
    with p1, p2:
        res = await w.run_pass()
    assert res.deltas_applied == 1
    assert len(retired_calls) == 1
