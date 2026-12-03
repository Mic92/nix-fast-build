import asyncio
import os
import sys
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

FAKE_CACHIX_DAEMON = f"""#!{sys.executable}
import socket, sys, time
args = sys.argv[1:]
if args[:2] == ["daemon", "run"]:
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(args[args.index("--socket") + 1])
    sock.listen()
    while True:
        time.sleep(1)
"""

# Runs the command locally with $REMOTE_PREFIX replaced by $REMOTE_ROOT.
# Paths under $REMOTE_PREFIX thus exist only on the "remote" side.
FAKE_SSH = """#!/usr/bin/env bash
while [ "$1" != "--" ]; do shift; done
shift
cmd="$*"
exec bash -c "${cmd//$REMOTE_PREFIX/$REMOTE_ROOT}"
"""


def install_fakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fakes: dict[str, str]
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, script in fakes.items():
        (bin_dir / name).write_text(script)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def test_cachix_daemon_exit_before_socket_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fakes(tmp_path, monkeypatch, {"cachix": FAKE_CACHIX})

    async def go() -> None:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(
                run_cachix_daemon(stack, tmp_path, "cache", Options())
            )

    with pytest.raises(Error, match="exited with code 1"):
        asyncio.run(asyncio.wait_for(go(), timeout=10))


def test_cachix_daemon_remote_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fakes(
        tmp_path, monkeypatch, {"cachix": FAKE_CACHIX_DAEMON, "ssh": FAKE_SSH}
    )
    remote_tmp_dir = Path("/nix-fast-build-test-remote")
    monkeypatch.setenv("REMOTE_PREFIX", str(remote_tmp_dir))
    monkeypatch.setenv("REMOTE_ROOT", str(tmp_path))

    async def go() -> None:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(
                run_cachix_daemon(
                    stack, remote_tmp_dir, "cache", Options(remote="host")
                )
            )

    asyncio.run(asyncio.wait_for(go(), timeout=10))
