# metagross/__init__.py
"""Metagross: eBPF GPU-call tracing for one Python script."""

from __future__ import annotations

import os
import sys


def _launched_as_module() -> bool:
    """Return whether this is `python -m metagross`, however it was spelled.

    A program that merely imports Metagross must keep its own import path,
    so the module being launched has to be this one.
    """
    if sys.argv[0] != "-m":  # set only while Python locates the -m module
        return False
    arguments = sys.orig_argv
    for index, argument in enumerate(arguments):
        if not argument.startswith("-") or argument.startswith("--"):
            continue
        if argument.endswith("mmetagross"):  # -mmetagross, -Bmmetagross
            return True
        if argument.endswith("m") and arguments[index + 1:index + 2] == ["metagross"]:
            return True  # -m metagross, -Bm metagross
    return False


def _pin_import_path() -> None:
    """Keep `python -m metagross` from importing out of a foreign directory.

    `-m` puts the working directory first on `sys.path`, and the controller
    normally runs as root. Drop that entry unless it is this installation,
    before anything else is imported.
    """
    if not _launched_as_module():
        return
    try:
        cwd = os.path.realpath(os.getcwd())
    except OSError:
        return
    package_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    if (sys.path and os.path.realpath(sys.path[0] or ".") == cwd
            and cwd != package_root):
        del sys.path[0]


_pin_import_path()  # must run before the imports below

import contextlib
import ctypes as ct
import dataclasses
import fcntl
import io
import json
import pwd
import select
import signal
import stat
import subprocess
import time
import traceback
from typing import NoReturn

__version__ = "0.1.2.dev0"

# The Python API. Every other name in this package is internal, whether or not
# it starts with an underscore, and can change in any release.
__all__ = ["__version__", "main", "span"]


def __getattr__(name: str):
    """Lazily re-export `metagross.span` (PEP 562).

    A plain top-level `from metagross._span import span` would force
    `metagross._profile` into `sys.modules` on every `import metagross`,
    including the unprivileged `--help` path
    (tests.test_target.TopLevelHelpTest.test_help_does_not_import_tracing_modules
    asserts it stays out). `_span` imports only `_profile` -- no cycle with
    this package -- but the import is deferred to first access of `span`
    regardless, to keep the module import itself free of that side effect.
    """
    if name == "span":
        from metagross._span import span

        return span
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class MetagrossError(Exception):
    """Base class for reported failures (exit 1)."""


class UsageError(MetagrossError):
    """Invalid command-line syntax (exit 2)."""


@dataclasses.dataclass
class Config:
    show_help: bool = False
    show_version: bool = False
    json_output: bool = False
    output_path: str | None = None
    project_root: str = "."
    dump_ebpf: bool = False
    show_stats: bool = False
    summary_output_path: str | None = None
    python_attribution: bool = True
    trace_families: frozenset[str] | None = None
    dashboard_port: int | None = None
    web: bool = False
    web_port: int | None = None
    allow_root_target: bool = False
    script: str | None = None
    script_args: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Credentials:
    uid: int
    gid: int
    user: str
    home: str


_FINAL_DRAIN_TIMEOUT_S = 2.0
_LIBCUDA_CHECK_INTERVAL_S = 0.1
# The initial PID namespace always has this inode (PROC_PID_INIT_INO).
_HOST_PID_NAMESPACE_INODE = 0xEFFFFFFC
_DASHBOARD_READY_TIMEOUT_S = 5.0
_DEFAULT_WEB_PORT = 8765
_TRACE_FAMILIES = frozenset(("launch", "memory", "copy", "sync"))
_VALUE_OPTIONS = frozenset((
    "--output", "--summary-output", "--project-root", "--trace",
    "--dashboard-port", "--web-port",
))

_USAGE = (
    "usage: metagross [--json] [--output FILE]\n"
    "           [--stats] [--summary-output FILE] [--project-root DIR]\n"
    "           [--trace FAMILIES] [--no-attribution] [--allow-root-target]\n"
    "           [--dashboard-port PORT | --web [--web-port PORT]]\n"
    "           script.py [script arguments...]\n"
    "       metagross [--trace FAMILIES] --ebpf\n"
    "       metagross view (--snapshot|--follow|--web) TRACE.jsonl\n"
    "       metagross view --web --receive [--port PORT]\n"
    "       metagross [-h|--help] [--version]\n"
    "\n"
    "Tracing a script needs root. Without an installed command, start\n"
    "Metagross as: sudo /usr/bin/python3 /path/to/checkout/metagross\n"
)


def _parse_trace_families(value: str) -> frozenset[str] | None:
    names = [name.strip() for name in value.split(",")]
    if not names or any(not name for name in names):
        raise UsageError("--trace requires a comma-separated family list")
    selected = frozenset(names)
    if "all" in selected:
        if len(selected) != 1:
            raise UsageError("--trace all cannot be combined with other families")
        return None
    unknown = selected - _TRACE_FAMILIES
    if unknown:
        supported = ", ".join(sorted(_TRACE_FAMILIES))
        raise UsageError(
            f"unknown trace family {sorted(unknown)[0]!r}; supported: {supported}"
        )
    return selected

def _parse_web_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise UsageError("--web-port must be an integer") from None
    if not 0 <= port <= 65_535:
        raise UsageError("--web-port must be between 0 and 65535")
    return port


def _parse_dashboard_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise UsageError("--dashboard-port must be an integer") from None
    if not 1 <= port <= 65_535:
        raise UsageError("--dashboard-port must be between 1 and 65535")
    return port


def parse_args(argv: list[str]) -> Config:
    cfg = Config()
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            cfg.show_help = True
            return cfg
        if arg == "--version":
            cfg.show_version = True
            return cfg
        if not arg.startswith("-"):
            cfg.script = arg
            cfg.script_args = list(argv[i + 1 :])
            _check_web_options(cfg)
            return cfg
        # Only `--name` and `--name=value` are options. A script whose name
        # starts with a dash is written as `./-name.py`.
        option, has_inline_value, inline_value = arg.partition("=")
        if not arg.startswith("--") or (
                has_inline_value and option not in _VALUE_OPTIONS):
            raise UsageError(f"unknown option: {arg}")
        arg = option
        if arg == "--json":
            cfg.json_output = True
        elif arg == "--ebpf":
            if cfg.dashboard_port is not None:
                raise UsageError("--dashboard-port cannot be combined with --ebpf")
            cfg.dump_ebpf = True
        elif arg == "--stats":
            cfg.show_stats = True
        elif arg == "--no-attribution":
            cfg.python_attribution = False
        elif arg == "--web":
            cfg.web = True
        elif arg == "--allow-root-target":
            cfg.allow_root_target = True
        elif arg in _VALUE_OPTIONS:
            if inline_value:
                value = inline_value
            elif not has_inline_value and i + 1 < len(argv):
                value = argv[i + 1]
                i += 1
            else:
                raise UsageError(f"{arg} requires a value")
            if arg == "--output":
                cfg.output_path = value
            elif arg == "--summary-output":
                cfg.summary_output_path = value
            elif arg == "--project-root":
                cfg.project_root = value
            elif arg == "--trace":
                cfg.trace_families = _parse_trace_families(value)
            elif arg == "--web-port":
                cfg.web_port = _parse_web_port(value)
            else:
                if cfg.dump_ebpf:
                    raise UsageError(
                        "--dashboard-port cannot be combined with --ebpf"
                    )
                cfg.dashboard_port = _parse_dashboard_port(value)
        else:
            raise UsageError(f"unknown option: {arg}")
        i += 1
    _check_web_options(cfg)
    if cfg.dump_ebpf:
        return cfg
    raise UsageError("missing target script")


def _check_web_options(cfg: Config) -> None:
    if cfg.web_port is not None and not cfg.web:
        raise UsageError("--web-port requires --web")
    if cfg.web and cfg.dashboard_port is not None:
        raise UsageError("--web cannot be combined with --dashboard-port")
    if cfg.web and cfg.dump_ebpf:
        raise UsageError("--web cannot be combined with --ebpf")


def validate_sudo(environ, invoker_lookup) -> Credentials | None:
    keys = ("SUDO_UID", "SUDO_GID", "SUDO_USER")
    present = [k for k in keys if k in environ]
    if not present:
        return None
    if len(present) != len(keys):
        raise MetagrossError(
            "incomplete sudo metadata: " + ", ".join(sorted(set(keys) - set(present)))
        )
    try:
        uid, gid = int(environ["SUDO_UID"]), int(environ["SUDO_GID"])
    except ValueError as exc:
        raise MetagrossError(f"non-numeric sudo metadata: {exc}") from None
    user = environ["SUDO_USER"]
    if uid == 0:
        return None
    try:
        pw = invoker_lookup(user)
    except KeyError:
        raise MetagrossError(f"unknown sudo user: {user!r}") from None
    if pw.pw_uid != uid or pw.pw_gid != gid:
        raise MetagrossError(
            f"sudo metadata mismatch for {user!r}: "
            f"env {uid}:{gid} vs passwd {pw.pw_uid}:{pw.pw_gid}"
        )
    return Credentials(uid, gid, user, pw.pw_dir)


def exit_status_from_wait(status: int) -> int:
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return os.WEXITSTATUS(status)


def _open_output_parent(path: str, uid: int) -> int:
    """Pin an absolute output parent without traversing untrusted links or owners."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(os.path.sep, flags)
    try:
        parent = os.path.dirname(path)
        current = os.path.sep
        # The leading empty component validates the already-open root.
        for component in parent.rstrip(os.path.sep).split(os.path.sep):
            if component:
                next_fd = os.open(component, flags, dir_fd=fd)
                os.close(fd)
                fd = next_fd
                current = os.path.join(current, component)
            info = os.fstat(fd)
            if info.st_uid not in (0, uid):
                raise MetagrossError(f"output {path!r} has an untrusted parent owner")
            if (info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                    and not info.st_mode & stat.S_ISVTX):
                raise MetagrossError(
                    f"output {path!r} is under {current!r}, which your group or "
                    "other users can write to; remove that permission "
                    "(chmod go-w) or write somewhere else"
                )
        # Root creates the file and hands it to `uid`, so the directory must
        # be one where `uid` could have created it: its own, or a shared
        # sticky one such as /tmp. Otherwise a caller who may only run
        # Metagross as root could plant a file it owns in /etc/cron.d.
        shared = info.st_mode & stat.S_ISVTX and info.st_mode & stat.S_IWOTH
        if info.st_uid != uid and not shared:
            raise MetagrossError(
                f"output {path!r} is in {current!r}, which does not belong "
                "to you; write to a directory of your own")
        return fd
    except BaseException:
        os.close(fd)
        raise


def open_trace_output(path: str, uid: int, gid: int, *, truncate: bool = True):
    """Open and validate the actual inode before any ownership or size change."""
    parent_fd = path_fd = fd = None
    try:
        absolute_path = os.path.join(os.getcwd(), path)
        name = os.path.basename(absolute_path)
        if name in ("", os.curdir, os.pardir):
            raise MetagrossError(f"output {path!r} must name a file")
        parent_fd = _open_output_parent(absolute_path, uid)
        flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            fd = os.open(name, flags | os.O_CREAT | os.O_EXCL, 0o600,
                         dir_fd=parent_fd)
            created = True
        except FileExistsError:
            path_fd = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC,
                              dir_fd=parent_fd)
            info = os.fstat(path_fd)
            if not stat.S_ISREG(info.st_mode):
                raise MetagrossError(f"output {path!r} is not a regular file")
            if info.st_uid != uid:
                raise MetagrossError(f"output {path!r} is not owned by uid {uid}")
            # Reopen the pinned regular inode, even if its pathname changes.
            fd = os.open(f"/proc/self/fd/{path_fd}", flags & ~os.O_NOFOLLOW)
            created = False
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise MetagrossError(f"output {path!r} is not a regular file")
        if created:
            os.fchown(fd, uid, gid)
        elif info.st_uid != uid:
            raise MetagrossError(f"output {path!r} is not owned by uid {uid}")
        elif info.st_nlink != 1:
            raise MetagrossError(f"output {path!r} has another hard link")
        if truncate:
            os.ftruncate(fd, 0)
        stream = os.fdopen(fd, "wb")
        fd = None  # The stream owns the descriptor from this point on.
        return stream
    except OSError as exc:
        raise MetagrossError(f"cannot open output {path!r}: {exc}") from None
    finally:
        if fd is not None:
            os.close(fd)
        if path_fd is not None:
            os.close(path_fd)
        if parent_fd is not None:
            os.close(parent_fd)


def _validate_output_paths(
    output_path: str | None, summary_output_path: str | None
) -> None:
    if output_path is None or summary_output_path is None:
        return
    if os.path.realpath(output_path) == os.path.realpath(summary_output_path):
        raise MetagrossError("trace output and summary output must be different files")


def _open_output_streams(output_path, summary_output_path, uid, gid, *, script):
    """Validate both sinks and transfer their open streams, not yet truncated.

    The caller empties them with `_truncate_outputs` once tracing is certain
    to start, so a failed start leaves an earlier capture intact.
    """
    _validate_output_paths(output_path, summary_output_path)
    try:
        script_info = os.stat(script)
        with contextlib.ExitStack() as opened:
            streams = []
            for path in (output_path, summary_output_path):
                if not path:
                    streams.append(None)
                    continue
                binary = opened.enter_context(
                    open_trace_output(path, uid, gid, truncate=False)
                )
                if os.path.samestat(script_info, os.fstat(binary.fileno())):
                    raise MetagrossError(f"output {path!r} is the target script")
                streams.append(opened.enter_context(
                    io.TextIOWrapper(binary, encoding="utf-8")
                ))
            trace, summary = streams
            if trace is not None and summary is not None:
                if os.path.samestat(os.fstat(trace.fileno()),
                                    os.fstat(summary.fileno())):
                    raise MetagrossError(
                        "trace output and summary output must be different files"
                    )
            opened.pop_all()
            return trace if trace is not None else sys.stderr, summary
    except OSError as exc:
        raise MetagrossError(f"cannot prepare output files: {exc}") from None


def _truncate_outputs(*streams) -> None:
    for stream in streams:
        if stream is not None and stream is not sys.stderr:
            os.ftruncate(stream.fileno(), 0)


def _validate_script(script: str, project_root: str) -> str:
    real = os.path.realpath(script)
    root = os.path.realpath(project_root)
    if not real.endswith(".py"):
        raise MetagrossError(f"target must be a .py file: {script!r}")
    if not os.path.isfile(real):
        raise MetagrossError(f"target script not found: {script!r}")
    # root already ends with os.sep only when it is the filesystem root
    # ("/"); appending another separator there ("//") would fail to
    # prefix-match every real path and reject all of them.
    root_prefix = root if root.endswith(os.sep) else root + os.sep
    if not real.startswith(root_prefix):
        raise MetagrossError(
            f"target {script!r} resolves outside project root {root!r}"
        )
    return real


def _exit_flushed(code: int) -> NoReturn:
    # Startup failures occur before exec and cannot finalize the forked
    # controller interpreter. Preserve their diagnostics before os._exit.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except OSError:
            pass
    os._exit(code)


def _drop_privileges(creds) -> None:
    """Drop the process to creds' group set, gid, and uid, in that order."""
    os.setgroups(os.getgrouplist(creds.user, creds.gid))
    os.setgid(creds.gid)
    os.setuid(creds.uid)
    os.environ["HOME"] = creds.home
    os.environ["USER"] = creds.user
    os.environ["LOGNAME"] = creds.user


_PR_SET_PDEATHSIG = 1
_PR_SET_NO_NEW_PRIVS = 38


def _forbid_new_privileges() -> None:
    """Keep the target from gaining privileges through setuid programs."""
    libc = ct.CDLL(None, use_errno=True)
    zero = ct.c_ulong(0)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, ct.c_ulong(1), zero, zero, zero) != 0:
        raise OSError(ct.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")


def _die_with_parent() -> None:
    """Have the kernel send this process SIGTERM when the controller exits.

    Without it, a controller that is killed leaves the script running with
    nobody tracing it or waiting for it. A change of credentials clears the
    setting, so this must follow the privilege drop; it survives the exec.
    """
    libc = ct.CDLL(None, use_errno=True)
    zero = ct.c_ulong(0)
    if libc.prctl(_PR_SET_PDEATHSIG, ct.c_ulong(signal.SIGTERM),
                  zero, zero, zero) != 0:
        raise OSError(ct.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")


def _machine() -> str:
    return os.uname().machine


def _in_host_pid_namespace() -> bool:
    """Return whether process IDs here are the ones the kernel reports.

    The probes filter on the script's process ID as eBPF sees it, which is
    its ID in the initial PID namespace. In any other namespace `os.fork()`
    returns a different number and no call would ever match.
    """
    try:
        return os.stat("/proc/self/ns/pid").st_ino == _HOST_PID_NAMESPACE_INODE
    except OSError:
        return True  # cannot tell; do not refuse on a guess


def _libcuda_mismatch_warning(
        mapped: dict[str, int], lib_path: str) -> str | None:
    """Return a warning if the target loaded a libcuda the probes are not on.

    The loader may pick another copy than `find_libcuda` did, and uprobes only
    fire for the probed file, whatever path it was reached by. The mapped
    path is the target's to choose, so its control characters are kept off
    the terminal.
    """
    probed = os.path.realpath(lib_path)
    if not mapped or probed in mapped:
        return None
    try:
        if os.stat(probed).st_ino in mapped.values():
            return None  # the probed file under another name
    except OSError:
        pass
    from metagross import _events

    return _events.printable(
        f"metagross: the script loaded {sorted(mapped)[0]}, but the probes "
        f"are on {probed}; its CUDA calls are not traced")


def _child_main(
    script, script_args, creds, barrier, profile_w, drops_fd, project_root,
    python_attribution
) -> NoReturn:
    """Drop credentials, await attachment, and exec the target interpreter."""
    os.environ.pop("METAGROSS_DASHBOARD_TOKEN", None)

    if creds is not None:
        _drop_privileges(creds)
    _forbid_new_privileges()
    _die_with_parent()

    # Acknowledge attachment after dropping privileges. Only the subsequent
    # close releases us, so output preparation can still abort the launch.
    with barrier:
        if barrier.recv(1) != b"\x01":
            _exit_flushed(1)
        barrier.sendall(b"\x01")
        if barrier.recv(1):
            _exit_flushed(1)

    # Pin the runner to this installation even when the target's working
    # directory has no Metagross package. Credentials are already dropped.
    package_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    bootstrap = (
        f"import sys; sys.path.insert(0, {package_root!r}); "
        "from metagross._target import main; del sys.path[0]; main()"
    )
    # Only this exec inherits the profile pipe and the drop counter. The
    # runner restores CLOEXEC on the pipe and closes the counter descriptor
    # before running target code.
    os.set_inheritable(profile_w, True)
    os.set_inheritable(drops_fd, True)
    interpreter_args = subprocess._args_from_interpreter_flags()
    # The stdlib helper omits -u; preserve effective stream buffering too.
    if getattr(sys.stdout, "write_through", False):
        interpreter_args.append("-u")
    os.execv(sys.executable, [
        sys.executable, *interpreter_args, "-c", bootstrap, str(profile_w),
        str(drops_fd), project_root,
        "1" if python_attribution else "0", script, *script_args,
    ])


@dataclasses.dataclass(frozen=True)
class _Dashboard:
    process: subprocess.Popen
    port: int
    token: str


def _start_private_dashboard(creds, port: int) -> _Dashboard:
    """Start the in-memory dashboard as the target user and wait until it listens.

    The producer token is generated here and crosses to the runner only
    through an inherited pipe: never the environment, argv, or the terminal.
    """
    import secrets

    token = secrets.token_urlsafe(32)
    token_r, token_w = os.pipe()
    ready_r, ready_w = os.pipe()
    package_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    bootstrap = (
        f"import sys; sys.path.insert(0, {package_root!r}); "
        "from metagross._dashboard import main; del sys.path[0]; "
        "sys.exit(main(sys.argv[1:]))"
    )
    env = {k: v for k, v in os.environ.items() if k != "METAGROSS_DASHBOARD_TOKEN"}
    drop = {}
    if creds is not None:
        env.update(HOME=creds.home, USER=creds.user, LOGNAME=creds.user)
        drop = dict(
            user=creds.uid,
            group=creds.gid,
            extra_groups=os.getgrouplist(creds.user, creds.gid),
        )
    try:
        # A new session keeps terminal Ctrl-C (meant for the target) away from
        # the dashboard; stdout is target-owned, so the runner gets /dev/null.
        process = subprocess.Popen(
            [
                sys.executable, *subprocess._args_from_interpreter_flags(),
                "-c", bootstrap,
                str(token_r), str(ready_w), str(port), str(os.getpid()),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            pass_fds=(token_r, ready_w),
            cwd="/",
            env=env,
            start_new_session=True,
            **drop,
        )
    except BaseException:
        for fd in (token_w, ready_r):
            os.close(fd)
        raise
    finally:
        for fd in (token_r, ready_w):
            os.close(fd)
    dashboard = None
    try:
        with os.fdopen(token_w, "wb") as token_file:
            token_file.write(token.encode("ascii"))
        bound_port = _read_ready_port(ready_r, _DASHBOARD_READY_TIMEOUT_S)
        if bound_port is not None:
            dashboard = _Dashboard(process, bound_port, token)
    except OSError:
        pass
    finally:
        os.close(ready_r)
        if dashboard is None:
            _stop_process(process)
    if dashboard is None:
        raise MetagrossError("cannot start the web dashboard")
    return dashboard


def _read_ready_port(fd: int, timeout_s: float) -> int | None:
    """Return the port line the runner writes once it listens, or None."""
    data = b""
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    deadline = time.monotonic() + timeout_s
    while not data.endswith(b"\n") and len(data) < 16:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not poller.poll(remaining * 1000):
            return None
        chunk = os.read(fd, 16)
        if not chunk:
            return None
        data += chunk
    try:
        return int(data)
    except ValueError:
        return None


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=_DASHBOARD_READY_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _stop_dashboard(dashboard: _Dashboard) -> None:
    _stop_process(dashboard.process)


def _serve_until_stopped(dashboard: _Dashboard) -> None:
    """Keep the finished capture viewable until Ctrl-C or SIGTERM."""
    print(
        "metagross: the target exited; the dashboard is still serving. "
        "Press Ctrl-C to stop it.",
        file=sys.stderr,
    )

    def _interrupt(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        dashboard.process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_live(cfg: Config) -> int:
    # 1. Root check; validate sudo metadata, or refuse to run the target as root.
    if os.geteuid() != 0:
        raise MetagrossError("must run as root (use sudo)")
    if _machine() != "x86_64":
        # The probes read launch arguments from the x86-64 calling
        # convention; elsewhere they would report plausible wrong values.
        raise MetagrossError(
            f"only x86-64 is supported; this machine is {_machine()}")
    if not _in_host_pid_namespace():
        raise MetagrossError(
            "not in the host PID namespace, so no CUDA call would be "
            "matched to the script; start the container with --pid=host")
    dashboard_token = None
    if cfg.dashboard_port is not None:
        from metagross import _publish

        try:
            dashboard_token = _publish.take_dashboard_token(os.environ)
        except _publish.DashboardPublishError as exc:
            raise MetagrossError(str(exc)) from None
    creds = validate_sudo(os.environ, pwd.getpwnam)
    if creds is None:
        if not cfg.allow_root_target:
            raise MetagrossError(
                "no sudo caller to run the script as; run through sudo, or "
                "pass --allow-root-target to run the script as root")
        print("metagross: running target as root", file=sys.stderr)
        uid, gid = 0, 0
    else:
        uid, gid = creds.uid, creds.gid
    if not cfg.web:
        return _trace(cfg, creds, uid, gid, cfg.dashboard_port, dashboard_token)

    # Start the dashboard before anything with side effects, so a busy port
    # fails before output files are truncated or the target is forked.
    port = _DEFAULT_WEB_PORT if cfg.web_port is None else cfg.web_port
    dashboard = _start_private_dashboard(creds, port)
    stop_requests: list[int] = []
    try:
        status = _trace(cfg, creds, uid, gid, dashboard.port, dashboard.token,
                        stop_requests=stop_requests)
        # A SIGTERM during the run asked for everything to stop.
        if not stop_requests:
            _serve_until_stopped(dashboard)
        return status
    finally:
        _stop_dashboard(dashboard)


def _cancel_start(pid):
    """Reap a blocked target before closing its release barrier."""
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        os.waitpid(pid, 0)


def _fork_target(cfg, script, creds, startup):
    """Fork the waiting target and register each resource as it opens."""
    import socket

    from metagross import _profile

    with contextlib.ExitStack() as child_ends:
        profile_r, profile_w = os.pipe()
        startup.callback(os.close, profile_r)
        child_ends.callback(os.close, profile_w)
        barrier, child_barrier = socket.socketpair()
        startup.enter_context(barrier)
        child_ends.enter_context(child_barrier)
        drops_fd = _profile.create_drop_counter()
        startup.callback(os.close, drops_fd)
        # A larger pipe reduces the chance of dropped profile records.
        with contextlib.suppress(OSError):
            fcntl.fcntl(profile_r, fcntl.F_SETPIPE_SZ, 1 << 20)

        pid = os.fork()
        if pid == 0:
            try:
                os.close(profile_r)
                barrier.close()
                _child_main(
                    script,
                    cfg.script_args,
                    creds,
                    child_barrier,
                    profile_w,
                    drops_fd,
                    cfg.project_root,
                    cfg.python_attribution,
                )
            except BaseException:
                traceback.print_exc()
            finally:
                _exit_flushed(1)
        startup.callback(_cancel_start, pid)
    return pid, barrier, profile_r, drops_fd


def _detach_probes(b) -> bool:
    """Report detach errors without interrupting the remaining cleanup."""
    try:
        b.cleanup()
    except Exception as exc:
        print(f"metagross: probe cleanup failed: {exc}", file=sys.stderr)
        return False
    return True


def _trace(cfg, creds, uid, gid, dashboard_port, dashboard_token,
           stop_requests=None) -> int:
    """Attach probes, run the target, and return its exit status.

    A SIGTERM received during the run is appended to `stop_requests`.
    """
    publisher = None

    # Validate the target, resolve libcuda, and load bcc (lazily, since
    # it is a privileged/optional dependency unneeded by unprivileged paths).
    from metagross import _bpf

    script = _validate_script(cfg.script, cfg.project_root)
    lib_path = _bpf.find_libcuda()
    try:
        from bcc import BPF
    except ImportError as exc:
        raise MetagrossError(
            f"bcc (BPF Compiler Collection) not available; install python3-bpfcc: {exc}"
        ) from None

    status = None
    reaped = False
    lost = 0
    dropped = 0
    lost_profile = 0
    libcuda_mismatch = False

    def _forward_sigterm(_signum, _frame):
        # Like Ctrl-C: the script decides how to stop, and its exit ends the
        # capture with a final summary.
        if stop_requests is not None:
            stop_requests.append(signal.SIGTERM)
        if not reaped:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    def _relay_interrupt(timeout=0):
        # A terminal interrupt (kernel sender) already went to the entire
        # foreground group. A signal sent to the controller needs relaying.
        info = signal.sigtimedwait({signal.SIGINT}, timeout)
        if info is not None and not reaped:
            with contextlib.suppress(OSError):
                if info.si_pid or os.getpgid(pid) != os.getpgrp():
                    os.kill(pid, signal.SIGINT)

    def _wait_untraced():
        nonlocal status, reaped
        while not reaped:
            _relay_interrupt(0.05)
            wpid, status = os.waitpid(pid, os.WNOHANG)
            reaped = wpid == pid
        _relay_interrupt()

    def _close_profile(fd):
        nonlocal trace_failed
        try:
            os.close(fd)
        except OSError as exc:
            trace_failed = True
            print(f"metagross: profile cleanup failed: {exc}", file=sys.stderr)

    wall_minus_mono_ns = time.time_ns() - time.monotonic_ns()
    with contextlib.ExitStack() as startup:
        stream, summary_stream = _open_output_streams(
            cfg.output_path, cfg.summary_output_path, uid, gid, script=script
        )
        if stream is not sys.stderr:
            startup.enter_context(stream)
        if summary_stream is not None:
            startup.enter_context(summary_stream)
        try:
            pid, barrier, profile_r, drops_fd = _fork_target(
                cfg, script, creds, startup)
        except OSError as exc:
            raise MetagrossError(f"cannot start target: {exc}") from exc

        # Attach probes filtered to the child's exact TGID.
        from metagross import _events, _profile

        try:
            selected_apis = _bpf.select_apis(cfg.trace_families)
            b = BPF(text=_bpf.build_source(pid, selected_apis))
            startup.callback(_detach_probes, b)
            resolver = _bpf.dlsym_resolver(lib_path)
            attachments = _bpf.resolve_attachments(selected_apis, resolver)
            if not attachments:
                raise MetagrossError("no symbols found for selected trace families")
            for att in attachments:
                b.attach_uprobe(
                    name=lib_path, sym=att.symbol, fn_name=f"enter_{att.api.base}", pid=pid
                )
                b.attach_uretprobe(
                    name=lib_path, sym=att.symbol, fn_name=f"exit_{att.api.base}", pid=pid
                )
        except Exception as exc:
            raise MetagrossError(f"failed to attach probes: {exc}") from exc

        if dashboard_port is not None:
            from metagross import _publish

            try:
                # The receiver must be the invoking user's (or root's), before
                # the token or any event is sent to it.
                _publish.require_own_receiver(dashboard_port, {0, uid})
                publisher = _publish.DashboardPublisher(
                    dashboard_port,
                    dashboard_token,
                    os.path.basename(script),
                )
                startup.callback(publisher.close)
                publisher.start()
            except Exception as exc:
                raise MetagrossError(f"cannot start dashboard delivery: {exc}") from exc

        # Prepare both event sources before releasing the script.
        try:
            joiner = _events.Joiner()
            renderer = _events.Renderer(stream, cfg.json_output, wall_minus_mono_ns, pid)
            stats = (
                _events.CaptureStats()
                if cfg.show_stats or summary_stream is not None or publisher is not None
                else None
            )
            render_broken = False
            trace_failed = False
            publisher_error_reported = False

            def _report_publisher_error(message: str | None = None) -> None:
                nonlocal publisher_error_reported
                if publisher is None or publisher_error_reported:
                    return
                error = message if message is not None else publisher.pop_error()
                if error is not None:
                    print(f"metagross: {error}", file=sys.stderr)
                    publisher_error_reported = True

            def _emit_all(events):
                nonlocal render_broken
                emitted = False
                for event in events:
                    enriched = joiner.enrich(event)
                    if stats is not None:
                        stats.observe(enriched)
                    if publisher is not None:
                        try:
                            publisher.offer(
                                _events.event_record(enriched, wall_minus_mono_ns, pid)
                            )
                        except Exception as exc:
                            publisher.drop_event(
                                "dashboard event normalization failed: "
                                f"{type(exc).__name__}"
                            )
                        _report_publisher_error()
                    if render_broken:
                        continue
                    try:
                        renderer.emit(enriched)
                        emitted = True
                    except MetagrossError as exc:
                        print(f"metagross: {exc}", file=sys.stderr)
                        render_broken = True
                if emitted and not render_broken:
                    try:
                        renderer.flush()
                    except MetagrossError as exc:
                        print(f"metagross: {exc}", file=sys.stderr)
                        render_broken = True

            def _on_ring_event(_ctx, data, size):
                joiner.on_gpu_event(_bpf.decode_event(ct.string_at(data, size)))

            b["events"].open_ring_buffer(_on_ring_event)
            profile_reader = _profile.ProfileReader(profile_r, drops_fd=drops_fd)
        except Exception as exc:
            raise MetagrossError(f"failed to open ring buffer: {exc}") from exc

        # Preserve previous captures until the child confirms it is waiting.
        try:
            barrier.sendall(b"\x01")
            if barrier.recv(1) != b"\x01":
                raise BrokenPipeError
        except BaseException as exc:
            if publisher is not None:
                publisher.abort("target exited before tracing began")
            if not isinstance(exc, OSError):
                raise
            raise MetagrossError("target exited before tracing began") from None
        try:
            profile_reader.start()
        except BaseException as exc:
            if publisher is not None:
                publisher.abort("cannot start profile reader")
            if not isinstance(exc, Exception):
                raise
            raise MetagrossError(f"cannot start profile reader: {exc}") from exc
        restore_signals = startup.enter_context(contextlib.ExitStack())
        previous_sigterm = signal.signal(signal.SIGTERM, _forward_sigterm)
        restore_signals.callback(signal.signal, signal.SIGTERM, previous_sigterm)
        # Consume SIGINT between batches so it cannot interrupt attribution.
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        restore_signals.callback(signal.pthread_sigmask, signal.SIG_SETMASK, previous_mask)
        try:
            _truncate_outputs(stream, summary_stream)
        except BaseException as exc:
            if publisher is not None:
                publisher.abort("cannot prepare output files")
            if not isinstance(exc, Exception):
                raise
            raise MetagrossError(f"cannot prepare output files: {exc}") from None
        # After release, wait for the script even if tracing fails.
        startup.pop_all()

    try:
        barrier.close()
        libcuda_check_due = time.monotonic() + _LIBCUDA_CHECK_INTERVAL_S
        renderer.header()
        while not reaped:
            # Every call that returned before this instant is handed over
            # by the poll below. The profile drain after it can take long,
            # so history is pruned relative to this time.
            ring_drained_ns = time.monotonic_ns()
            # Do not sleep on the ring buffer while profile records are
            # waiting to be decoded.
            b.ring_buffer_poll(0 if profile_reader.has_backlog() else 50)
            _relay_interrupt()
            for rec in profile_reader.poll():
                joiner.on_profile_record(rec)
            _emit_all(joiner.flush(
                time.monotonic_ns(),
                delivered_until_ns=ring_drained_ns,
                profile_drained_ns=profile_reader.drained_ns))
            if (libcuda_check_due is not None
                    and time.monotonic() >= libcuda_check_due):
                mapped = _bpf.loaded_libcuda(pid)
                libcuda_check_due = (
                    None if mapped
                    else time.monotonic() + _LIBCUDA_CHECK_INTERVAL_S)
                warning = _libcuda_mismatch_warning(mapped, lib_path)
                if warning is not None:
                    libcuda_mismatch = True
                    print(warning, file=sys.stderr)
            wpid, status = os.waitpid(pid, os.WNOHANG)
            reaped = wpid == pid
        # Child has exited (status captured above): drain whatever remains
        # once more. Use ring_buffer_consume() when available so events
        # committed just before the child exited (adaptive-wakeup) are not
        # missed by a plain poll(0).
        try:
            b.ring_buffer_consume()
        except AttributeError:
            b.ring_buffer_poll(0)
        # Normally the write end is already closed (the child that held it
        # is gone) and this reaches EOF quickly. But a grandchild the target
        # forked without exec could still hold profile_w open, so this must
        # never block forever: bound the wait with a wall-clock deadline and
        # stop on EOF or timeout, whichever comes first.
        deadline = time.monotonic() + _FINAL_DRAIN_TIMEOUT_S
        for rec in profile_reader.drain_to_eof(deadline):
            joiner.on_profile_record(rec)
        _emit_all(joiner.flush(time.monotonic_ns(), force=True))

        # Report loss counters as warnings and detach probes.
        lost = b["counters"][ct.c_int(0)].value
        dropped = b["counters"][ct.c_int(1)].value
        lost_profile = profile_reader.lost_records()
        if lost:
            print(f"metagross: lost {lost} events (ring buffer or call table "
                  "full)", file=sys.stderr)
        if dropped:
            print(f"metagross: dropped {dropped} nested calls", file=sys.stderr)
        hook_replacements = profile_reader.hook_replacements()
        if hook_replacements:
            print("metagross: the target replaced the profiling hook "
                  f"{hook_replacements} time(s); calls made on the affected "
                  "threads afterwards are unattributed", file=sys.stderr)
        ended_early = profile_reader.ended_early()
        if ended_early:
            print("metagross: the profile stream stopped before the script's "
                  "normal exit (the script was killed or closed the tracer's "
                  "descriptors, or the tracer fell behind); its last calls "
                  "are unattributed", file=sys.stderr)
        identity_losses = profile_reader.identity_losses()
        if identity_losses:
            print(f"metagross: lost {identity_losses} profile records because a "
                  f"function, path or span exceeded {_profile.MAX_NAME_BYTES} "
                  "UTF-8 bytes or could not be encoded", file=sys.stderr)
        overrun = lost_profile - hook_replacements - ended_early - identity_losses
        if overrun > 0:
            print(f"metagross: lost {overrun} profile records (writer overrun)",
                  file=sys.stderr)
        refused = joiner.refused_attributions
        if refused:
            print(f"metagross: left {refused} calls unattributed because "
                  "the profile history for them was missing or late",
                  file=sys.stderr)
    except Exception as exc:
        trace_failed = True
        # A failure in the tracer must not take the script down with it.
        # Stop tracing, let the script finish, and report its own status.
        if reaped:
            print(f"metagross: {exc}", file=sys.stderr)
        else:
            print(f"metagross: tracing stopped on an error: {exc}; the "
                  "script continues untraced", file=sys.stderr)
            # Keep emptying the profile pipe: full, it would make the script
            # wait; closed, it would raise SIGPIPE in a script that restored
            # the default handler.
            profile_reader.discard()
    finally:
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(_close_profile, profile_r)
            cleanup.callback(_close_profile, drops_fd)
            cleanup.callback(restore_signals.close)
            cleanup.callback(_wait_untraced)
            if not _detach_probes(b):
                trace_failed = True
            if stream is not sys.stderr:
                try:
                    stream.close()
                except OSError as exc:
                    render_broken = True
                    print(f"metagross: {exc}", file=sys.stderr)

    target_exit_status = exit_status_from_wait(status)
    if stats is not None:
        summary = stats.snapshot(
            lost_events=lost,
            dropped_nested_calls=dropped,
            observed_outstanding_bytes=joiner.allocs.total_bytes,
            render_failed=render_broken,
            trace_failed=trace_failed,
            lost_profile_records=lost_profile,
            refused_attributions=joiner.refused_attributions,
            libcuda_mismatch=libcuda_mismatch,
        )
        selected_families = (
            _TRACE_FAMILIES if cfg.trace_families is None else cfg.trace_families
        )
        summary["configuration"] = {
            "trace_families": sorted(selected_families),
            "python_attribution": cfg.python_attribution,
            "attached_symbol_variants": len(attachments),
            "attached_probes": len(attachments) * 2,
        }
        summary["target"] = {
            "pid": pid,
            "script": script,
            "exit_status": target_exit_status,
        }
        # A signal can still kill the interpreter after the atexit marker.
        if os.WIFSIGNALED(status):
            summary["complete"] = False
        if cfg.show_stats:
            capture = summary["capture"]
            print(
                "metagross: stats "
                f"events={capture['events']} "
                f"attributed={capture['attributed']} "
                f"unknown={capture['unknown_attribution']} "
                f"errors={capture['cuda_errors']} "
                f"lost={capture['lost_events']} "
                f"dropped={capture['dropped_nested_calls']} "
                f"lost_profile={capture['lost_profile_records']} "
                f"refused={capture['refused_attributions']} "
                f"complete={str(summary['complete']).lower()}",
                file=sys.stderr,
            )
        if summary_stream is not None:
            try:
                json.dump(summary, summary_stream, indent=2, sort_keys=True)
                summary_stream.write("\n")
                summary_stream.flush()
            except OSError as exc:
                print(f"metagross: summary output failed: {exc}", file=sys.stderr)
            finally:
                try:
                    summary_stream.close()
                except OSError as exc:
                    print(f"metagross: {exc}", file=sys.stderr)
        if publisher is not None:
            try:
                result = publisher.finish(summary)
                _report_publisher_error(result.error)
            except Exception as exc:
                publisher.abort("dashboard finalization failed")
                _report_publisher_error(
                    f"dashboard finalization failed: {type(exc).__name__}"
                )
            finally:
                publisher.close()

    return target_exit_status


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "view":
        from metagross import _viewer

        return _viewer.main(argv[1:])
    try:
        cfg = parse_args(argv)
    except UsageError as exc:
        print(f"metagross: {exc}\n{_USAGE}", file=sys.stderr, end="")
        return 2
    if cfg.show_help:
        print(_USAGE, end="")
        return 0
    if cfg.show_version:
        print(f"metagross {__version__}")
        return 0
    if cfg.dump_ebpf:
        from metagross import _bpf

        try:
            print(_bpf.build_source(0, _bpf.select_apis(cfg.trace_families)))
            sys.stdout.flush()
        except BrokenPipeError:
            # The reader (`| head`) left; keep the interpreter's exit flush quiet.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    # 11. Route to the live launcher; report tracer failures as exit 1.
    try:
        return run_live(cfg)
    except MetagrossError as exc:
        print(f"metagross: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        # Ctrl-C before run_live's own loop is watching (e.g. during BPF
        # compile/attach, or during header/counter prints outside the
        # loop) must still exit 130 instead of an unhandled traceback.
        return 130
