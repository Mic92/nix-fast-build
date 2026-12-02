import asyncio
import os
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from nix_fast_build import Options
from nix_fast_build.errors import Error
from nix_fast_build.processes import run_cachix_daemon

FAKE_CACHIX = """#!/usr/bin/env bash
echo "Neither auth token nor signing key are present." >&2
exit 1
"""


def test_cachix_daemon_exit_before_socket_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "cachix").write_text(FAKE_CACHIX)
    (bin_dir / "cachix").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    async def go() -> None:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(
                run_cachix_daemon(stack, tmp_path, "cache", Options())
            )

    with pytest.raises(Error, match="exited with code 1"):
        asyncio.run(asyncio.wait_for(go(), timeout=10))
