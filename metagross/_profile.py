# metagross/_profile.py
"""Profiling hooks run inside the traced child; record codec (wire v5)."""
from __future__ import annotations

import atexit
import contextvars
import ctypes as ct
import fcntl
import mmap
import os
import queue
import select
import signal
import struct
import sys
import threading
import time
import weakref

# Frame "kind" values used by FrameTimeline.on_record and everywhere a
# decoded frame record is consumed. They are not the wire rtype (see below),
# just call-vs-return direction.
CALL, RETURN = 0, 1

# Wire record types (the `rtype` byte in the common header). CALL and RETURN
# here are deliberately not reused as names: `_FRAME_CALL_RTYPE` /
# `_FRAME_RETURN_RTYPE` carry the CALL/RETURN distinction on the wire, kept
# private because nothing outside this module needs the raw byte value; the
# public `CALL`/`RETURN` kind constants above must stay 0/1 for
# FrameTimeline.on_record and the many tests that call it directly.
HELLO = 0
FRAME_DEF = 1
_FRAME_CALL_RTYPE = 2
_FRAME_RETURN_RTYPE = 3
SPAN_SET = 4    # a thread's active span is now this name
SPAN_CLEAR = 5  # a thread has no active span
HOOK_REPLACED = 6  # the target swapped out the profiling hook
END = 7  # the target is exiting normally; the stream is whole up to here
IDENTITY_LOST = 8  # a frame or span cannot be represented without loss

_WIRE_VERSION = 5
_SEQ_MOD = 2**32
MAX_NAME_BYTES = 1024  # fits the viewer and keeps frame definitions below PIPE_BUF
_MAX_FRAMES = 1 << 16  # distinct frames the controller keeps per capture
_COUNTER_SIZE = ct.sizeof(ct.c_uint64)
# Linux ABI values for Python builds made with older headers.
_MFD_CLOEXEC = 0x0001
_MFD_ALLOW_SEALING = 0x0002
_F_ADD_SEALS = 1033
_F_SEAL_SHRINK = 0x0002
_F_SEAL_GROW = 0x0004
_MAX_QUEUED_CHUNKS = 256  # 64 KiB reads the controller may fall behind by
_POLL_CHUNKS = 8  # 64 KiB reads decoded per call, so the caller's loop keeps turning
_MUST_DELIVER_TIMEOUT_S = 1.0  # wait on a full pipe for a record that must arrive
_STALL_COOLDOWN_S = 30.0  # after such a wait times out, do not wait again this soon

# Every record starts with this 6-byte common header.
_COMMON = struct.Struct("<BIB")  # rtype, seq, _reserved
_HELLO_BODY = struct.Struct("<BIQ")  # version, pid, start_ns
_FRAME_DEF_PREFIX = struct.Struct("<IIIHH")  # frame_id, line, _pad, func_len, path_len
# CALL/RETURN carry only the interned frame_id; FRAME_DEF (above) is what
# assigns func/path/line to that id, once, the first time a frame is seen.
_FRAME_REF_BODY = struct.Struct("<IQI")  # tid, ts_ns, frame_id
_SPAN_SET_PREFIX = struct.Struct("<IQH")  # tid, ts_ns, name_len
_SPAN_CLEAR_BODY = struct.Struct("<IQ")  # tid, ts_ns
_TIMESTAMP_BODY = struct.Struct("<Q")  # HOOK_REPLACED, END, IDENTITY_LOST

_FRAME_RTYPE_BY_KIND = {CALL: _FRAME_CALL_RTYPE, RETURN: _FRAME_RETURN_RTYPE}
_KIND_BY_FRAME_RTYPE = {_FRAME_CALL_RTYPE: CALL, _FRAME_RETURN_RTYPE: RETURN}

_seq = 0


def _next_seq() -> int:
    """Return the next per-child sequence number and advance the counter.

    Not internally locked: callers that can race (the profiling hook, which
    threading.setprofile fires on every target thread) must hold their own
    lock around `_next_seq()` and the matching write so a record's seq and
    its position in the pipe stay in the same order. Single-threaded callers
    (encoders, tests) need nothing extra.
    """
    global _seq
    seq = _seq
    _seq = (_seq + 1) % _SEQ_MOD
    return seq


def record_type(record_bytes: bytes) -> int:
    """Return the rtype byte of an encoded record."""
    return _COMMON.unpack_from(record_bytes)[0]


def encode_hello(pid: int, start_ns: int) -> bytes:
    seq = _next_seq()
    return (_COMMON.pack(HELLO, seq, 0)
            + _HELLO_BODY.pack(_WIRE_VERSION, pid & 0xFFFFFFFF,
                               start_ns & 0xFFFFFFFFFFFFFFFF))


def _encode_name(name: str) -> bytes | None:
    """Never turn distinct names into the same prefix or replacement text."""
    if len(name) > MAX_NAME_BYTES:
        return None
    try:
        encoded = name.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return encoded if len(encoded) <= MAX_NAME_BYTES else None


def _encode_frame_def(frame_id, func, path, line) -> bytes | None:
    func_bytes = _encode_name(func)
    path_bytes = _encode_name(path)
    if func_bytes is None or path_bytes is None:
        return None
    seq = _next_seq()
    return (_COMMON.pack(FRAME_DEF, seq, 0)
            + _FRAME_DEF_PREFIX.pack(frame_id, line, 0, len(func_bytes), len(path_bytes))
            + func_bytes + path_bytes)


def _encode_frame_ref(kind, tid, ts_ns, frame_id) -> bytes:
    rtype = _FRAME_RTYPE_BY_KIND[kind]
    seq = _next_seq()
    return _COMMON.pack(rtype, seq, 0) + _FRAME_REF_BODY.pack(tid, ts_ns, frame_id)


class _FrameEmitter:
    """Intern (func, path, line) frames to a small integer id.

    Writes one FRAME_DEF the first time a frame is seen, then a CALL/RETURN
    carrying only that frame_id thereafter. `write` is called once per
    finished record's bytes (never given a merged blob), so a caller that
    wants to inspect or drop-and-count individual records can do so.

    Owns its own lock, held across every `_next_seq()` + `write()` pair
    (`emit` and `span` alike). Both run on every target thread, so without
    one lock they race on the module-global `_next_seq()` counter and the
    interleaving of their writes, producing out-of-order or duplicate seqs
    on the wire and manufacturing false gaps. No reentrancy hazard: `emit`
    only runs inside the profiling hook, where Python does not re-enter the
    hook, and `report_span` records a thread's new span before it calls
    `span`, so the hook has nothing left to report from inside the write.
    """

    def __init__(self, write):
        self._write = write
        self._frames: dict[tuple[str, str, int], int] = {}
        self._next_id = 0
        self._lock = threading.Lock()

    def emit(self, kind, tid, ts, func, path, line) -> None:
        key = (func, path, line)
        with self._lock:
            frame_id = self._frames.get(key)
            if frame_id is None:
                frame_id = self._next_id
                definition = _encode_frame_def(frame_id, func, path, line)
                if definition is None:
                    self._write(_encode_marker(IDENTITY_LOST, ts))
                    return
                if self._write(definition) is False:
                    # The definition never left, so a reference to it would
                    # name a frame the reader does not know. Its unused seq
                    # shows the reader a gap; define the frame again later.
                    return
                self._next_id += 1
                self._frames[key] = frame_id
            self._write(_encode_frame_ref(kind, tid, ts, frame_id))

    def span(self, tid, ts, name) -> None:
        with self._lock:
            self._write(encode_span(tid, ts, name))

    def hook_replaced(self, ts) -> None:
        with self._lock:
            self._write(encode_hook_replaced(ts))

    def end(self, ts) -> None:
        with self._lock:
            self._write(encode_end(ts))


def _fd_identity(fd: int):
    """Return what tells one open file from another, or None if `fd` is closed."""
    try:
        info = os.fstat(fd)
    except OSError:
        return None
    return info.st_dev, info.st_ino


def create_drop_counter() -> int:
    """Create a fixed-size counter shared across the target's exec."""
    flags = _MFD_CLOEXEC | _MFD_ALLOW_SEALING
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("metagross-drops", flags)
    else:
        fd = ct.CDLL(None, use_errno=True).memfd_create(b"metagross-drops", flags)
        if fd < 0:
            raise OSError(ct.get_errno(), "cannot create profile drop counter")
    try:
        os.ftruncate(fd, _COUNTER_SIZE)
        # A truncated mapping would fault on the next counter update.
        fcntl.fcntl(fd, _F_ADD_SEALS, _F_SEAL_SHRINK | _F_SEAL_GROW)
    except BaseException:
        os.close(fd)
        raise
    return fd


def map_drop_counter(fd: int) -> ct.c_uint64:
    """Map an aligned counter without retaining a target descriptor."""
    # Python before 3.13 cannot map without keeping an extra, low-numbered
    # descriptor. The target must be free to close and reuse every number.
    libc = ct.CDLL(None, use_errno=True)
    libc.mmap.argtypes = (ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int,
                          ct.c_int, ct.c_long)
    libc.mmap.restype = ct.c_void_p
    address = libc.mmap(None, _COUNTER_SIZE, mmap.PROT_READ | mmap.PROT_WRITE,
                        mmap.MAP_SHARED, fd, 0)
    if address == ct.c_void_p(-1).value:
        raise OSError(ct.get_errno(), "cannot map profile drop counter")
    counter = ct.c_uint64.from_address(address)
    # Never unmap under a live writer, even during interpreter shutdown.
    cleanup = weakref.finalize(counter, libc.munmap, ct.c_void_p(address),
                               ct.c_size_t(_COUNTER_SIZE))
    cleanup.atexit = False
    return counter


def _checked_writer(fd, write):
    """Pin and validate the endpoint for each write, including retries."""
    identity = _fd_identity(fd)

    def send(data):
        # Another thread may replace fd between validation and the write.
        pinned = os.dup(fd)
        try:
            if identity is None or _fd_identity(pinned) != identity:
                raise OSError("profile descriptor replaced")
            write(pinned, data)
        finally:
            os.close(pinned)

    return send


def _wait_writable(fd: int, timeout_s: float) -> None:
    """Sleep until `fd` accepts a write, fails, or the timeout passes."""
    poller = select.poll()  # not select(): the fd number may exceed 1023
    try:
        poller.register(fd, select.POLLOUT)
        poller.poll(timeout_s * 1000)
    except OSError:
        pass  # the write that follows reports what is wrong


class _DropCountWriter:
    """Write profile records through a non-blocking fd; drop-and-count
    ordinary records under pipe overrun, and wait briefly for the ones that
    must arrive.

    A FRAME_DEF assigns the frame_id later CALL/RETURN records reference,
    a HOOK_REPLACED tells the reader to stop trusting open frames, and an
    END tells it nothing was dropped at the tail, so these are waited for
    while the pipe is full. The wait is bounded: a controller that has
    stopped reading must not hang the target. Once a wait times out the
    capture is incomplete whatever happens next, so no further wait is made
    for `_STALL_COOLDOWN_S`: a controller that is slow but alive costs the
    target one timeout in that period, not one per record.
    Every other record type is best-effort: on `BlockingIOError` (EAGAIN,
    pipe full) it is dropped and counted rather than blocking the target's
    own thread on tracer backpressure.

    `write` returns False when the record did not go out, so the emitter can
    skip a reference to a frame whose definition was dropped.

    The reader finds a dropped record only when a later one arrives, and a
    target that then stays inside library code writes none. Each drop is
    therefore also reported through a shared counter, including a terminal
    write error that leaves the profile pipe open.

    The descriptors are numbers in the target's own process. A target that
    closes the descriptors it inherited can later be handed the same numbers
    for its own files, so the writer stops for good (`closed`) on any write
    error other than a full pipe, including a change of destination.
    """

    def __init__(self, fd: int, write_record=None, clock=time.monotonic,
                 counter=None, wait_writable=_wait_writable,
                 on_closed=lambda: None):
        self._fd = fd
        self._write_record = write_record or _checked_writer(fd, os.write)
        self._clock = clock
        self._wait_writable = wait_writable
        self._on_closed = on_closed
        self._no_wait_before = 0.0
        self._counter = counter
        self.dropped = 0
        self.closed = False

    def _report_loss(self, *, terminal=False) -> None:
        # The emitter lock serializes writers. Never need a spare descriptor
        # to report that duplicating the profile descriptor just failed.
        if terminal:
            self.closed = True
        else:
            self.dropped += 1
        if self._counter is not None:
            self._counter.value = self.dropped + int(terminal)

    def write(self, data: bytes) -> bool:
        if self.closed:
            # Each thread that still emits is told, so it can drop its hook.
            self._on_closed()
            return False
        # Every record is well under PIPE_BUF (the largest, a FRAME_DEF,
        # is at most 6 + 16 + 2*MAX_NAME_BYTES bytes), so a successful os.write
        # on a pipe is always atomic here: the return value is never a
        # partial write that would itself desync the reader's byte stream.
        if record_type(data) in (FRAME_DEF, HOOK_REPLACED, END):
            return self._write_or_time_out(data)
        try:
            self._write_record(data)
        except BlockingIOError:
            self._report_loss()
            return False
        except OSError:
            # Closed by the target (EBADF) or by the controller (EPIPE). A
            # broken trace pipe must never kill the target, and the number
            # must not be written to again: the target may reuse it.
            self._report_loss(terminal=True)
            return False
        return True

    def _write_or_time_out(self, data: bytes) -> bool:
        now = self._clock()
        may_wait = now >= self._no_wait_before
        deadline = now + _MUST_DELIVER_TIMEOUT_S if may_wait else now
        while True:
            try:
                self._write_record(data)
            except BlockingIOError:
                now = self._clock()
                if now >= deadline:
                    # The reader learns of this from the seq hole a later
                    # record shows, or from the stream ending without END.
                    if may_wait:
                        self._no_wait_before = now + _STALL_COOLDOWN_S
                    self._report_loss()
                    return False
                # This runs under `_FrameEmitter`'s lock, so sleep in the
                # kernel until the pipe has room instead of spinning: other
                # target threads then queue behind an idle thread, not a
                # busy one.
                self._wait_writable(self._fd, deadline - now)
                continue
            except OSError:
                self._report_loss(terminal=True)
                return False
            return True


def encode_span(tid, ts_ns, name) -> bytes:
    """Encode the span now active on a thread; `None` means no span."""
    if name is None:
        return (_COMMON.pack(SPAN_CLEAR, _next_seq(), 0)
                + _SPAN_CLEAR_BODY.pack(tid, ts_ns))
    name_bytes = _encode_name(name)
    if name_bytes is None:
        return _encode_marker(IDENTITY_LOST, ts_ns)
    return (_COMMON.pack(SPAN_SET, _next_seq(), 0)
            + _SPAN_SET_PREFIX.pack(tid, ts_ns, len(name_bytes)) + name_bytes)


def _encode_marker(rtype, ts_ns) -> bytes:
    return _COMMON.pack(rtype, _next_seq(), 0) + _TIMESTAMP_BODY.pack(ts_ns)


def encode_hook_replaced(ts_ns) -> bytes:
    return _encode_marker(HOOK_REPLACED, ts_ns)


def encode_end(ts_ns) -> bytes:
    return _encode_marker(END, ts_ns)


class RecordReader:
    """Decode the profile wire format into tagged tuples.

    Every record carries a per-child `seq`. A `seq` that does not match what
    this reader expects next means one or more records never arrived (a
    full pipe, a dropped write, or a lost HELLO); on a mismatch it emits a
    synthetic `("gap", ts_ns)` tuple BEFORE the record that revealed the
    gap, so a caller (the Joiner) can fail closed before trusting anything
    past the hole. `_expected` starts as None (no HELLO seen yet), so if the
    very first record is not a HELLO, that alone is treated as a gap rather
    than silently trusting an unannounced stream.
    """

    def __init__(self):
        self._buf = b""
        self._expected = None
        self.version = None
        # frame_id -> (func, path, line). Never cleared, including on a
        # gap: the emitter references a frame only after its FRAME_DEF was
        # written, so a definition always precedes its use and ids never
        # desync.
        self._frames: dict[int, tuple] = {}
        # Total records lost to gaps: the sum of seq deltas across every
        # detected gap, plus the (should-not-happen) defensive drops below.
        # This is the authoritative loss count surfaced in the summary --
        # the writer's own `_DropCountWriter.dropped` exists only for
        # testing the writer in isolation, because the child cannot
        # reliably flush a final count once its pipe is overrunning.
        self.lost_records = 0
        # The part of `lost_records` that seq holes showed: records the
        # writer dropped and a later record revealed.
        self.revealed_drops = 0
        self.hook_replacements = 0
        self.identity_losses = 0
        # Records dropped after the last one that arrived leave no seq hole
        # to find. Every target writes END when it exits normally.
        self._ended = False
        self.ended_early = False
        # A gap revealed on a record with no ts_ns of its own (FRAME_DEF,
        # HELLO) is not reported immediately: it is held here and emitted
        # with the ts of the next record that DOES carry a real ts_ns, so
        # the Joiner's fail-closed horizon is as tight as possible instead
        # of falling back to "now" at decode time. `finalize()` flushes it
        # as `("gap", None)` if the stream ends before that happens.
        self._pending_gap = False

    def feed(self, data: bytes) -> list[tuple]:
        # One buffer per call and an offset into it: slicing the remainder
        # off after every record would copy the chunk once per record.
        buf = self._buf + data
        size = len(buf)
        pos = 0
        out: list[tuple] = []
        while size - pos >= _COMMON.size:
            rtype, seq, _reserved = _COMMON.unpack_from(buf, pos)
            body = pos + _COMMON.size
            if rtype == HELLO:
                end = body + _HELLO_BODY.size
                if size < end:
                    break
                version, _pid, _start_ns = _HELLO_BODY.unpack_from(buf, body)
                self.version = version
                if self._expected is None:
                    # The very first record ever: this HELLO establishes
                    # the baseline itself, not a gap against one.
                    self._expected = (seq + 1) % _SEQ_MOD
                else:
                    # A HELLO seen after the stream already started --
                    # never happens in production (the child sends exactly
                    # one), but route it through the same gap check as
                    # every other rtype for a uniform invariant.
                    self._note_seq(seq, out, None)
            elif rtype == FRAME_DEF:
                names = body + _FRAME_DEF_PREFIX.size
                if size < names:
                    break
                frame_id, line, _pad, fl, pl = _FRAME_DEF_PREFIX.unpack_from(
                    buf, body)
                if fl > MAX_NAME_BYTES or pl > MAX_NAME_BYTES:
                    return self._corrupt(out)  # the hook never writes this
                end = names + fl + pl
                if size < end:
                    break
                func = buf[names:names + fl].decode("utf-8", "replace")
                path = buf[names + fl:end].decode("utf-8", "replace")
                # FRAME_DEF carries no ts_ns of its own; a gap revealed here
                # has an unknown ts until the next timestamped record.
                self._note_seq(seq, out, None)
                if frame_id in self._frames or len(self._frames) < _MAX_FRAMES:
                    self._frames[frame_id] = (func, path, line)
            elif rtype in (_FRAME_CALL_RTYPE, _FRAME_RETURN_RTYPE):
                end = body + _FRAME_REF_BODY.size
                if size < end:
                    break
                tid, ts_ns, frame_id = _FRAME_REF_BODY.unpack_from(buf, body)
                self._note_seq(seq, out, ts_ns)
                frame = self._frames.get(frame_id)
                if frame is None:
                    # A frame past the _MAX_FRAMES cap, or a corrupt id.
                    # Never guess a frame, and never clear the map on the
                    # strength of one bad id. Dropping the record alone
                    # would leave the caller on top of the stack and name
                    # it for the unknown frame's calls, so report a gap.
                    self.lost_records += 1
                    out.append(("gap", ts_ns))
                else:
                    kind = _KIND_BY_FRAME_RTYPE[rtype]
                    out.append(("frame", kind, tid, ts_ns, *frame))
            elif rtype == SPAN_SET:
                name_at = body + _SPAN_SET_PREFIX.size
                if size < name_at:
                    break
                tid, ts_ns, nl = _SPAN_SET_PREFIX.unpack_from(buf, body)
                if nl > MAX_NAME_BYTES:
                    return self._corrupt(out)
                end = name_at + nl
                if size < end:
                    break
                name = buf[name_at:end].decode("utf-8", "replace")
                self._note_seq(seq, out, ts_ns)
                out.append(("span", tid, ts_ns, name))
            elif rtype == SPAN_CLEAR:
                end = body + _SPAN_CLEAR_BODY.size
                if size < end:
                    break
                tid, ts_ns = _SPAN_CLEAR_BODY.unpack_from(buf, body)
                self._note_seq(seq, out, ts_ns)
                out.append(("span", tid, ts_ns, None))
            elif rtype in (HOOK_REPLACED, IDENTITY_LOST, END):
                end = body + _TIMESTAMP_BODY.size
                if size < end:
                    break
                (ts_ns,) = _TIMESTAMP_BODY.unpack_from(buf, body)
                self._note_seq(seq, out, ts_ns)
                if rtype == END:
                    self._ended = True
                else:
                    # Open frames and spans can no longer be trusted.
                    if rtype == HOOK_REPLACED:
                        self.hook_replacements += 1
                    else:
                        self.identity_losses += 1
                    self.lost_records += 1
                    out.append(("gap", ts_ns))
            else:
                return self._corrupt(out)  # unknown rtype
            pos = end
        self._buf = buf[pos:]
        return out

    def _corrupt(self, out: list) -> list:
        """Drop a stream that cannot be resynchronized, and fail closed.

        An unknown rtype or an impossible length leaves no boundary to trust;
        never raise, wait for more bytes, or spin on the same ones.
        """
        self._buf = b""
        out.append(("gap", None))
        return out

    def _note_seq(self, seq: int, out: list, ts_ns) -> None:
        mismatch = self._expected is None or seq != self._expected
        if mismatch:
            if self._expected is not None:
                missing = (seq - self._expected) % _SEQ_MOD
                self.lost_records += missing
                self.revealed_drops += missing
            self._pending_gap = True
        if self._pending_gap and ts_ns is not None:
            out.append(("gap", ts_ns))
            self._pending_gap = False
        self._expected = (seq + 1) % _SEQ_MOD

    def finalize(self) -> list:
        """Flush an unresolved pending gap once the stream ends.

        A gap first revealed on a no-ts record is normally reported with
        the ts of the next real-ts record (see `_note_seq`). If the
        stream ends (EOF) before one arrives, that tighter horizon never
        materializes; fall back to the `("gap", None)` shape so the
        Joiner still fails closed via its own monotonic clock.
        """
        if not self._pending_gap:
            return []
        self._pending_gap = False
        return [("gap", None)]

    def end_of_stream(self) -> list:
        """Flush once no more bytes will come.

        The target can die before its first HELLO. Even an empty stream
        is incomplete without END.
        Either way nothing after the last record received can be trusted.
        """
        if not self._ended:
            self._ended = True  # count it once
            self.ended_early = True
            self.lost_records += 1
            self._pending_gap = True
        return self.finalize()


class ProfileReader:
    """Drain the profile pipe on a background thread; decode on the caller.

    The thread does nothing but blocking os.read into a queue, so the pipe
    empties as fast as the kernel delivers. RecordReader and every consumer
    stay single-threaded on the caller (the main event loop). The queue is
    bounded: if the caller falls behind, the pipe fills and the target drops
    and counts records instead of growing this process without limit.
    """

    def __init__(self, fd: int, max_chunks: int = _MAX_QUEUED_CHUNKS,
                 drops_fd: int | None = None):
        self._pipe_fd = fd  # owned by the controller
        self._poller = select.poll()
        self._poller.register(fd, select.POLLIN)
        self._drops_fd = drops_fd
        self._q: queue.Queue = queue.Queue(maxsize=max_chunks)
        self._reader = RecordReader()
        self._thread = threading.Thread(target=self._run, name="metagross-profile",
                                        daemon=True)
        self._busy = False  # the thread holds bytes that are not queued yet
        self._discarding = False
        self._announced_drops = 0
        self.at_eof = False
        # The latest instant at which the stream was seen empty: every record
        # the target wrote before it has been returned by `poll`, and every
        # record it dropped before it has been reported as a gap.
        self.drained_ns = 0

    def start(self) -> None:
        # The thread owns a private descriptor so the controller can close
        # its end independently, including if startup fails.
        self._fd = os.dup(self._pipe_fd)
        try:
            self._thread.start()
        except BaseException:
            if self._thread.ident is None:
                os.close(self._fd)
            raise

    def _run(self) -> None:
        try:
            # Only the controller's event loop should consume SIGINT.
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
            # poll objects cannot be shared by concurrent callers.
            poller = select.poll()
            poller.register(self._fd, select.POLLIN)
            while True:
                # Wait without taking the bytes, and raise the flag before
                # taking them, so `_stream_is_empty` never finds the pipe
                # empty while a chunk is on its way to the queue.
                poller.poll()
                self._busy = True
                data = os.read(self._fd, 65536)
                if not (self._discarding and data):
                    self._q.put(data)
                self._busy = False
                if not data:
                    break  # EOF: write end closed
        except Exception as exc:
            self._q.put(exc)  # report failure even before the first HELLO
        finally:
            try:
                os.close(self._fd)  # close our own dup only
            except OSError:
                pass
    # If a grandchild the target forked keeps the write end open past the
    # final-drain deadline, this thread stays blocked in os.read on its dup;
    # the daemon thread and its dup are reclaimed at process exit, which is
    # imminent once run_live returns. Do not close the dup from another thread.

    def discard(self) -> None:
        """Stop keeping what the target writes, but keep emptying the pipe.

        For a capture abandoned while the target runs on. The read end stays
        open and drained, so the target neither waits on a full pipe nor
        writes into a closed one.
        """
        self._discarding = True
        while True:  # the thread may be waiting for room to queue a chunk
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _consume(self, item) -> list:
        if isinstance(item, Exception):
            self.at_eof = True
            raise OSError(f"profile reader failed: {item}") from item
        if not item:
            self.at_eof = True
            return self._reader.end_of_stream()
        return self._reader.feed(item)

    def lost_records(self) -> int:
        """Return the reader's total lost-record count (sum of gap deltas).

        This is the authoritative loss count for the summary: the writer's
        own dropped-count exists only for unit-testing the writer in
        isolation (see `_DropCountWriter`).
        """
        return self._reader.lost_records

    def hook_replacements(self) -> int:
        """Return how often the target replaced the profiling hook."""
        return self._reader.hook_replacements

    def identity_losses(self) -> int:
        """Return the number of frames or spans with unrepresentable names."""
        return self._reader.identity_losses

    def ended_early(self) -> bool:
        """Return whether the stream stopped without the target's END."""
        return self._reader.ended_early

    def has_backlog(self) -> bool:
        """Return whether `poll` left chunks it has not decoded yet."""
        return not self.at_eof and not self._q.empty()

    def poll(self, max_chunks: int = _POLL_CHUNKS) -> list:
        out = []
        for _ in range(max_chunks):
            if self.at_eof:
                break
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            out.extend(self._consume(item))
        if self._reader._pending_gap and not self.has_backlog():
            # A gap revealed on a no-ts record is normally resolved by the
            # next real-ts record (see RecordReader._note_seq), but poll()
            # is called roughly every event-loop tick and the resolving
            # record may not have arrived yet even under normal operation.
            # Left unresolved across ticks, a pre-gap CALL whose RETURN was
            # ALSO dropped under the same overrun could sit in the timeline
            # long enough for Joiner.flush's >100ms hold window to release
            # a GPU event against it -- exactly the leaked-frame
            # mis-attribution on_gap exists to prevent. Flush it now as
            # ("gap", None) rather than risk that: intentionally
            # over-conservative (a resolving record merely in flight across
            # a chunk boundary gets ("gap", now) for one flush), but only
            # under overrun, and never a guessed frame either way.
            out.extend(self._reader.finalize())
        drained_ns = time.monotonic_ns()
        if self.at_eof or self._stream_is_empty():
            if self._has_hidden_drops():
                out.append(("gap", None))
            self.drained_ns = drained_ns
        return out

    def _stream_is_empty(self) -> bool:
        """Return whether no written byte is still on its way to `poll`.

        The order matters: pipe, then the thread's flag, then the queue. Bytes
        the thread took from the pipe are behind the flag until they are in
        the queue, and only `poll` empties the queue.
        """
        return not self._poller.poll(0) and not self._busy and self._q.empty()

    def _has_hidden_drops(self) -> bool:
        """Return whether the target dropped records no later one revealed.

        Only meaningful while the stream is empty. A thread reports its own
        drops before it makes another call, so the count covers every record
        that could have changed the stack a delivered call was made from.
        """
        if self._drops_fd is None:
            return False
        raw = os.pread(self._drops_fd, _COUNTER_SIZE, 0)
        dropped = int.from_bytes(raw, sys.byteorder)
        known = max(self._reader.revealed_drops, self._announced_drops)
        if dropped <= known:
            return False
        self._announced_drops = dropped
        return True

    def drain_to_eof(self, deadline: float) -> list:
        out = []
        while not self.at_eof:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = self._q.get(timeout=remaining)
            except queue.Empty:
                break
            out.extend(self._consume(item))
        if not self.at_eof:
            # Timed out waiting for real EOF (e.g. a forked grandchild
            # still holds the write end open past the final-drain
            # deadline). This is still the terminal drain call before the
            # joiner's final forced flush, so a gap still pending -- one
            # revealed on a no-ts record with no later real-ts record to
            # resolve it -- must be flushed now rather than left to
            # silently vanish (fail-closed). The target itself has exited,
            # so its END would have arrived by now.
            out.extend(self._reader.end_of_stream())
        return out


_EXCLUDED_PARTS = ("site-packages", "dist-packages")
_SELF_DIR = os.path.dirname(os.path.realpath(__file__))


class _ProjectClassifier:
    """Cache project membership by source path."""

    def __init__(self, project_root: str):
        self.root = os.path.realpath(project_root)
        self.root_prefix = (self.root if self.root.endswith(os.sep)
                            else self.root + os.sep)
        self._path_cache: dict[str, bool] = {}

    def includes(self, path: str) -> bool:
        cached = self._path_cache.get(path)
        if cached is not None:
            return cached
        real = os.path.realpath(path)
        # "<string>", "<frozen ...>" and similar names belong to code with no
        # source file; resolved as a path they would land under the cwd.
        included = (not path.startswith("<")
                    and real.startswith(self.root_prefix))
        if included and real.startswith(_SELF_DIR + os.sep):
            included = False
        if included:
            relative = real[len(self.root_prefix):]
            included = not any(
                part in _EXCLUDED_PARTS for part in relative.split(os.sep)
            )
        self._path_cache[path] = included
        return included

    def metadata(self, code) -> tuple[str, str, int] | None:
        """Return the frame identity for this source file, if included."""
        # Equal code objects can come from different files. Cache membership
        # by path and let the emitter intern the resulting frame tuple.
        if not self.includes(code.co_filename):
            return None
        return code.co_name, code.co_filename, code.co_firstlineno


_current_emitter: "_FrameEmitter | None" = None


def current_emitter() -> "_FrameEmitter | None":
    """Return the installed `_FrameEmitter`, or `None` if profiling is not
    installed (or has been disabled, e.g. in a forked child).
    """
    return _current_emitter


class OpenSpan:
    """One `metagross.span()` block; `name` becomes None once it closes."""

    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name


# The spans open in the running context, outermost first. A context variable
# gives every thread and every asyncio task its own stack.
open_spans: contextvars.ContextVar[tuple[OpenSpan, ...]] = (
    contextvars.ContextVar("metagross_open_spans", default=()))
_reported_span = threading.local()  # the span last written for this thread
_spans_used = False


def report_span() -> None:
    """Write this thread's active span if it changed since the last report.

    `span()` calls this when a block opens and closes. From the first span
    on, the profiling hook also calls it whenever the running context's
    innermost span differs from the last report, which is how a switch
    between asyncio tasks reaches the tracer.
    """
    global _spans_used
    emitter = _current_emitter
    if emitter is None:
        return
    _spans_used = True
    stack = open_spans.get()
    name = stack[-1].name if stack else None
    if stack and name is None:
        # A span inherited from another context has since closed.
        open_spans.set(())
    if name != getattr(_reported_span, "name", None):
        # Record the change before writing it: the write makes Python calls,
        # and the hook must find nothing left to report from inside them.
        _reported_span.name = name
        emitter.span(threading.get_native_id(), time.monotonic_ns(), name)


def install(write_fd: int, project_root: str,
            counter=None, *, attribution: bool = True) -> None:
    """Mark target startup and shutdown, optionally tracking project frames."""
    global _current_emitter, _spans_used
    _spans_used = False
    target_pid = os.getpid()
    try:
        os.write(write_fd, encode_hello(target_pid, time.monotonic_ns()))
    except OSError:
        pass  # broken trace pipe must never kill the target

    # Only after HELLO is safely on the wire does the fd go non-blocking:
    # an EAGAIN on HELLO itself would desync the reader's very first
    # expected seq before anything downstream can recover from it.
    os.set_blocking(write_fd, False)
    pipe_identity = _fd_identity(write_fd)

    def close_in_forked_child() -> None:
        # A worker holding the pipe open would delay EOF for its parent.
        if pipe_identity is not None and _fd_identity(write_fd) == pipe_identity:
            try:
                os.close(write_fd)
            except OSError:
                pass

    if not attribution:
        writer = _DropCountWriter(write_fd)

        def mark_exit():
            if os.getpid() == target_pid:
                writer.write(encode_end(time.monotonic_ns()))

        os.register_at_fork(after_in_child=close_in_forked_child)
        atexit.register(mark_exit)
        return

    local = threading.local()
    classifier = _ProjectClassifier(project_root)

    def stop_profiling() -> None:
        # The trace channel is gone: stop paying for the hook. Each thread
        # removes its own the next time it has a record to write.
        global _current_emitter
        if _current_emitter is emitter:
            _current_emitter = None  # first: `audit` must not write from here
        threading.setprofile(None)
        sys.setprofile(None)

    writer = _DropCountWriter(write_fd, counter=counter, on_closed=stop_profiling)
    emitter = _FrameEmitter(writer.write)
    _current_emitter = emitter

    def hook(frame, event, arg):
        if event == "call":
            kind = CALL
            if _spans_used:
                # A resumed asyncio task starts with a call event in its own
                # context, and any Python frame can be that first one.
                stack = open_spans.get()
                if ((stack[-1].name if stack else None)
                        != getattr(_reported_span, "name", None)):
                    report_span()
        elif event == "return":
            kind = RETURN
        else:
            return
        metadata = classifier.metadata(frame.f_code)
        if metadata is None:
            return
        tid = getattr(local, "tid", None)
        if tid is None:
            tid = local.tid = threading.get_native_id()
        func, path, line = metadata
        ts_ns = time.monotonic_ns()
        # threading.setprofile fires this hook on every target thread; the
        # seq assignment and the write(s) that carry it must stay ordered
        # together, or the reader sees seqs out of order and manufactures
        # false gaps (see _next_seq's docstring). emit() may issue two
        # writes (a first-sight FRAME_DEF, then the CALL/RETURN) that must
        # land back-to-back -- and a span report on another thread must
        # not interleave with either. `emitter`'s own
        # lock (held inside `emit`) covers both concerns; there is no
        # separate lock here to take.
        emitter.emit(kind, tid, ts_ns, func, path, line)

    def _disable_in_forked_child() -> None:
        # A target that forks without exec (e.g. multiprocessing/DataLoader
        # workers) inherits this hook, the pipe fd, and this module's seq
        # counter at its current value. eBPF only tracks the original
        # tgid's GPU calls, so a forked child's own profile records were
        # never load-bearing for attribution -- but if it kept emitting
        # them into the SAME pipe with a copied (colliding) seq sequence,
        # the reader would see interleaved/duplicate seqs and manufacture
        # continuous false gaps, corrupting the PARENT's real attribution.
        # Stop tracing in the child instead.
        #
        # Deadlock note: this function's own entry fires the still-active
        # `hook` as a profile "call" event before the body below runs and
        # clears it. That is safe only because `_ProjectClassifier` excludes
        # every file under this package's own directory (_SELF_DIR), so
        # `hook` returns before reaching `emitter.emit()` -- and its
        # internal `emitter._lock` -- for any frame defined in _profile.py,
        # including this one. Do not relax that self-exclusion, or a lock
        # some other thread held at the moment of fork (and so is held
        # forever in this single-threaded child) would deadlock right here.
        global _current_emitter
        _current_emitter = None  # first: `audit` must not write from here
        sys.setprofile(None)
        threading.setprofile(None)
        if not writer.closed:
            close_in_forked_child()

    os.register_at_fork(after_in_child=_disable_in_forked_child)

    def audit(event, args):
        # sys.setprofile is audited before it takes effect, from Python and
        # from the C API alike. If the hook is still this thread's profile
        # function, the target is about to replace it.
        if (event == "sys.setprofile" and _current_emitter is emitter
                and sys.getprofile() is hook):
            emitter.hook_replaced(time.monotonic_ns())

    def end_stream() -> None:
        # Registered before the script runs, so it runs after the script's
        # own exit handlers. A forked child must not end its parent's stream.
        if _current_emitter is emitter:
            if threading.getprofile() is not hook:
                # `threading.setprofile` is not audited. Threads started
                # after the script called it ran without the hook.
                emitter.hook_replaced(time.monotonic_ns())
            emitter.end(time.monotonic_ns())

    threading.setprofile(hook)
    sys.setprofile(hook)
    sys.addaudithook(audit)
    atexit.register(end_stream)
