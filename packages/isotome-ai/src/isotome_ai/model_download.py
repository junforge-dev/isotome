"""Bounded HTTP range transfers for pinned, size-known model archives."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from http.client import IncompleteRead
import os
from socket import SHUT_RDWR, socket as _Socket
from threading import Event, Lock
from urllib import error, request

PART_SIZE = 4 * 1024 * 1024
_NETWORK_FAILURE = (error.URLError, TimeoutError, ConnectionError, IncompleteRead)


class _RangeUnavailable(Exception):
    pass


def _open(url, bounds, context):
    headers = {'Accept-Encoding': 'identity'}
    if bounds is not None:
        headers['Range'] = f'bytes={bounds[0]}-{bounds[1]}'
    response = request.urlopen(request.Request(url, headers=headers),
                               timeout=8 if bounds == (0, 0) else 20, context=context)
    if url.startswith('https://') and not response.geturl().startswith('https://'):
        response.close()
        raise error.URLError('Model download redirected outside HTTPS')
    return response


def _check_range(response, start, end, size):
    length = response.headers.get('Content-Length')
    if (response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}'
            or length is not None and length != str(end - start + 1)
            or response.headers.get('Content-Encoding', 'identity').lower() != 'identity'):
        raise _RangeUnavailable()


def _copy_body(response, destination, length, check, advance):
    remaining = length
    while remaining:
        check()
        block = response.read1(min(256 * 1024, remaining))
        if not block:
            raise IncompleteRead(b'', remaining)
        destination.write(block)
        remaining -= len(block)
        advance(len(block))
    check()
    if response.read1(1):
        raise _RangeUnavailable()


def _whole(response, path, size, check, progress):
    if response.status != 200:
        raise error.URLError(f'Unexpected HTTP {response.status} for complete model')
    count = 0

    def advance(length):
        nonlocal count
        count += length
        progress(count)

    with path.open('wb') as output:
        try:
            _copy_body(response, output, size, check, advance)
        except _RangeUnavailable as exc:
            raise error.URLError('Model exceeds its pinned size') from exc


def fetch(url, path, size, context, cancel, progress):
    """Write one temporary file. The caller verifies the full SHA before publication."""
    stopped = Event()
    lock = Lock()
    received = 1
    active_sockets = set()

    def check():
        if cancel.is_set() or stopped.is_set():
            raise InterruptedError('Installation cancelled')

    def advance(length):
        nonlocal received
        with lock:
            received += length

    @contextmanager
    def open_part(start, end):
        with _open(url, (start, end), context) as response:
            _check_range(response, start, end, size)
            # HTTPResponse.close() can block on BufferedReader's lock held by
            # read1(). Shut down its underlying socket to wake a stalled read.
            raw = getattr(getattr(response, 'fp', None), 'raw', None)
            sock = getattr(raw, '_sock', None)
            if not callable(getattr(sock, 'shutdown', None)):
                check()
                yield response  # A wrapped transport still has the bounded read timeout.
                return
            with lock:
                check()
                active_sockets.add(sock)
            try:
                yield response
            finally:
                with lock:
                    active_sockets.discard(sock)

    def part(start, end, repair=False):
        # A dropped response resumes exactly where this writer stopped.
        with path.open('r+b') as output:
            output.seek(start)
            for _ in range(1 if repair else 2):
                check()
                pos = output.tell()
                try:
                    with open_part(pos, end) as response:
                        _copy_body(response, output, end - pos + 1, check, advance)
                    return
                except error.HTTPError as exc:
                    exc.close()
                    if exc.code not in (408, 429) and exc.code < 500:
                        raise _RangeUnavailable() from exc
                    if repair:
                        raise
                except _NETWORK_FAILURE:
                    if repair:
                        raise
                except OSError:
                    check()
                    raise
                check()
                if output.tell() > end:
                    # The expected body arrived. The complete file hash still
                    # guards the result if the final connection close failed.
                    return
            return output.tell(), end

    def parallel():
        check()
        with _open(url, (0, 0), context) as probe:
            if probe.status == 200:
                # Some origins ignore Range. Consume this response without a second GET.
                _whole(probe, path, size, check, progress)
                return
            _check_range(probe, 0, 0, size)
            with path.open('wb') as output:
                _copy_body(probe, output, 1, check, lambda _: None)
        progress(1)
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix='model-download') as pool:
            futures = set()
            gaps = []
            try:
                for start in range(1, size, PART_SIZE):
                    futures.add(pool.submit(part, start, min(start + PART_SIZE, size) - 1))
                while futures or gaps:
                    check()
                    if not futures:
                        start, end = gaps.pop()
                        futures.add(pool.submit(part, start, end, True))
                    done, futures = wait(futures, timeout=.1, return_when=FIRST_COMPLETED)
                    for job in done:
                        missing = job.result()
                        if missing:
                            gaps.append(missing)
                    with lock:
                        count = received
                    progress(count)
            finally:
                stopped.set()
                for job in futures:
                    job.cancel()
                with lock:
                    for sock in active_sockets:
                        try:
                            sock.shutdown(SHUT_RDWR)
                        except Exception:
                            # Best effort for closed sockets and transport wrappers.
                            # Preserve the exception that triggered cancellation.
                            pass
                        if os.name == 'nt' and isinstance(sock, _Socket):
                            try:
                                # Winsock shutdown() does not wake a peer-stalled recv(),
                                # and sock.close() defers _real_close() while SocketIO holds _io_refs.
                                _Socket._real_close(sock)
                            except Exception:
                                pass

    try:
        parallel()
        return
    except (_RangeUnavailable, *_NETWORK_FAILURE):
        # All workers have released their independent file handles before truncation.
        stopped.clear()
        check()
    with _open(url, None, context) as response:
        _whole(response, path, size, check, progress)
