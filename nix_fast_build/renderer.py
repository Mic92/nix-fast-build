"""Shared pieces of the build log renderers (CI and TTY)."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .log_format import (
    BuildLogLine,
    LogEvent,
    Message,
    PhaseChanged,
    PlainLine,
)
from .term import sanitize_line


def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class Host(Protocol):
    """What BuildOutput needs from the renderer that owns it."""

    clock: Callable[[], float]

    def emit_live_line(self, build: "BuildOutput", line: str) -> None: ...


@dataclass(eq=False)  # identity-hashed so renderers can keep sets
class BuildOutput:
    """Per-build log sink fed by the internal-json parser."""

    attr: str
    drv_path: str
    renderer: Host
    started_at: float
    last_output_at: float
    lines: deque[str]
    # Level-0 Nix error messages kept outside the ring buffer so sibling
    # output under --keep-going cannot evict earlier dependency failures.
    # Each entry stores (first_line_seq, sanitized_lines).
    error_messages: deque[tuple[int, tuple[str, ...]]] = field(
        default_factory=lambda: deque(maxlen=1_000)
    )
    phase: str | None = None
    streaming: bool = False
    # 1-based total_lines sequence where live streaming began on stall.
    streamed_from: int | None = None
    # Total lines ever added; differs from len(lines) once the ring
    # buffer rotates. Lets followers track progress without indexing.
    total_lines: int = 0

    def on_event(self, event: LogEvent) -> None:
        match event:
            case BuildLogLine(line=line) | PlainLine(line=line):
                self._add_line(sanitize_line(line))
            case PhaseChanged(phase=phase):
                self.phase = phase
                self._add_line(f"@ phase {phase}")
            case Message(level=level, msg=msg) if level <= 2:
                msg_lines = tuple(sanitize_line(line) for line in msg.splitlines())
                start_seq = self.total_lines + 1
                for line in msg_lines:
                    self._add_line(line)
                if level == 0 and msg_lines:
                    self.error_messages.append((start_seq, msg_lines))

    def _add_line(self, line: str) -> None:
        self.last_output_at = self.renderer.clock()
        self.lines.append(line)
        self.total_lines += 1
        if self.streaming:
            self.renderer.emit_live_line(self, line)

    def missing_error_lines(
        self, visible_from: int, *, whole_messages: bool = False
    ) -> list[str]:
        """Return level-0 error lines emitted before 1-based sequence visible_from."""
        out: list[str] = []
        for start_seq, msg_lines in self.error_messages:
            end_seq = start_seq + len(msg_lines) - 1
            if end_seq < visible_from or (whole_messages and start_seq < visible_from):
                out.extend(msg_lines)
            elif start_seq < visible_from:
                out.extend(msg_lines[: visible_from - start_seq])
        return out

    def failure_log(self, tail: int | None = None) -> list[str]:
        """Return failure log lines, prepending any level-0 errors dropped
        by buffer rotation or excluded by tail slicing."""
        lines = list(self.lines)
        if tail is not None and len(lines) > tail:
            lines = lines[-tail:]
        visible_from = self.total_lines - len(lines) + 1
        return [*self.missing_error_lines(visible_from), *lines]

    def elapsed(self) -> float:
        return self.renderer.clock() - self.started_at


class Renderer(Protocol):
    """Interface the build workers drive."""

    def start_build(self, attr: str, drv_path: str) -> BuildOutput: ...

    def finish_build(self, build: BuildOutput, rc: int) -> None: ...

    def abort_build(self, build: BuildOutput) -> None: ...

    def log_line(self, line: str) -> None:
        """Print one non-build line (e.g. nix-eval-jobs stderr).

        Subprocess output must go through the renderer: anything written
        to stderr behind the TTY display's back lands inside the
        ephemeral region and corrupts it.
        """
