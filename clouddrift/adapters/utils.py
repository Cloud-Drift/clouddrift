import concurrent.futures
import logging
import os
from datetime import datetime
from io import BufferedIOBase, BufferedWriter
from typing import Callable, Sequence
from urllib.error import HTTPError, URLError

import requests
from aiohttp.client_exceptions import (
    ClientConnectorDNSError,
    ClientConnectorError,
    ClientError,
)
from tenacity import (
    RetryCallState,
    WrappedFn,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tqdm import tqdm

_DISABLE_SHOW_PROGRESS = False  # purely to de-noise our test suite output, should never be used/configured outside of that.
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}


def _before_call(rcs: RetryCallState):
    if rcs.attempt_number > 1:
        _logger.warn(
            f"retrying request for (fn, args): {(rcs.fn, rcs.args)}, attempt: {rcs.attempt_number}"
        )


_CHUNK_SIZE = 1_048_576  # 1MiB
_logger = logging.getLogger(__name__)

standard_retry_protocol: Callable[[WrappedFn], WrappedFn] = retry(
    retry=retry_if_exception(
        lambda ex: isinstance(
            ex,
            (
                requests.Timeout,
                requests.ConnectionError,
                HTTPError,
                URLError,
                ClientConnectorDNSError,
                ClientError,
                ClientConnectorError,
            ),
        )
    ),
    wait=wait_exponential_jitter(
        initial=1.25, jitter=10
    ),  # ~ 20-25 minutes total time before completely failing
    stop=stop_after_attempt(10),
    before=_before_call,
)


def download_with_progress(
    download_map: Sequence[
        tuple[str, BufferedIOBase | str] | tuple[str, BufferedIOBase | str, float]
    ],
    show_list_progress: bool | None = None,
    desc: str = "Downloading files",
    custom_retry_protocol: Callable[[WrappedFn], WrappedFn] | None = None,
    skip_download: bool = False,
):
    if show_list_progress is None:
        show_list_progress = len(download_map) > 20
    if custom_retry_protocol is None:
        retry_protocol = standard_retry_protocol
    else:
        retry_protocol = custom_retry_protocol  # type: ignore

    executor = concurrent.futures.ThreadPoolExecutor()
    futures: dict[
        concurrent.futures.Future[None],
        tuple[str, BufferedIOBase | str],
    ] = dict()
    bar = None

    # Files already on disk before this call are never deleted on failure: a failed download
    # leaves them untouched since downloads are written to a temporary file first.
    preexisting = {
        request[1]
        for request in download_map
        if isinstance(request[1], str) and os.path.exists(request[1])
    }

    for request in download_map:
        if len(request) > 2:
            src, dst, exp_size = request
        else:
            src, dst = request
            exp_size = None

        futures[
            executor.submit(
                retry_protocol(_download_with_progress),
                src,
                dst,
                exp_size,
                not show_list_progress,
                skip_download,
            )
        ] = (src, dst)

    try:
        if show_list_progress:
            bar = tqdm(
                desc=desc,
                total=len(futures),
                unit="Files",
                disable=_DISABLE_SHOW_PROGRESS,
            )

        for fut in concurrent.futures.as_completed(futures):
            src, dst = futures[fut]
            ex = fut.exception(0)
            if ex is None:
                _logger.debug(f"Finished download job: ({src}, {dst})")
                if bar is not None:
                    bar.update(1)
            else:
                raise ex
    except Exception as e:
        _logger.error(
            f"Got the following exception: {str(e)}, cancelling all other jobs and cleaning up \
              any created resources."
        )
        for x in futures.keys():
            if not x.done():
                x.cancel()

        # Let the downloads already running finish before cleaning up their files.
        executor.shutdown(True)

        # Only remove the files created by this call.
        for x in futures.keys():
            src, dst = futures[x]
            if isinstance(dst, (str,)) and dst not in preexisting and os.path.exists(dst):
                os.remove(dst)
        raise e
    finally:
        executor.shutdown(True)
        if bar is not None:
            bar.close()


def _download_with_progress(
    url: str,
    output: str | BufferedIOBase,
    expected_size: float | None,
    show_progress: bool,
    skip_download: bool = False,
):
    if skip_download and isinstance(output, str) and os.path.exists(output):
        _logger.debug(f"skip_download=True: {output} assumed up to date; skipping.")
        return

    if isinstance(output, str) and os.path.exists(output):
        _logger.debug(f"File exists {output} checking for updates...")
        local_last_modified = os.path.getmtime(output)
        res: requests.Response | None = None

        # Get last modified time of the remote file
        try:
            res = requests.head(url, headers=_BROWSER_HEADERS, timeout=10)
            remote_last_modified_str = res.headers.get("Last-Modified")
            if remote_last_modified_str:
                remote_last_modified = datetime.strptime(
                    remote_last_modified_str,
                    "%a, %d %b %Y %H:%M:%S %Z",
                )

                # compare with local modified time
                if local_last_modified >= remote_last_modified.timestamp():
                    _logger.debug(f"File: {output} is up to date; skip download.")
                    return
            else:
                _logger.warning(
                    "Cannot determine if the file has been updated on the remote source. "
                    + "'Last-Modified' header not present in server response."
                )
        finally:
            if res is not None:
                res.close()

    bar: tqdm | None = None
    resp: requests.Response | None = None
    buffer: BufferedWriter | BufferedIOBase | None = None
    temp_output: str | None = None

    try:
        resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=60, stream=True)
        # Fail on HTTP errors (e.g. 403/404) instead of saving the error page as the file.
        resp.raise_for_status()
        temp_output = f"{output}.part" if isinstance(output, str) else None

        if isinstance(output, str) and temp_output is not None:
            buffer = open(temp_output, "wb")
        else:
            # If not a string, at runtime we expect a BufferedIOBase
            if not isinstance(output, BufferedIOBase):
                raise TypeError(
                    "output must be either a string path or a BufferedIOBase-like object."
                )
            buffer = output

        # Assert so mypy knows buffer can't be None
        assert buffer is not None

        # If server returns a length, use that
        content_length = resp.headers.get("Content-Length")
        if content_length:
            expected_size = float(content_length)

        # Show progress if requested
        if show_progress:
            bar = tqdm(
                desc=url,
                total=expected_size,
                unit="B",
                unit_scale=True,
                unit_divisor=_CHUNK_SIZE,
                nrows=2,
                disable=_DISABLE_SHOW_PROGRESS,
            )

        # Write chunks
        for chunk in resp.iter_content(_CHUNK_SIZE):
            if not chunk:
                break
            buffer.write(chunk)
            if bar is not None:
                bar.update(len(chunk))

        # If a path was passed in, rename temp file
        if isinstance(output, str) and temp_output is not None:
            if not buffer.closed:
                buffer.close()
            if os.path.exists(output):
                os.remove(output)
            os.rename(temp_output, output)

    finally:
        if resp is not None:
            resp.close()
        if buffer is not None and isinstance(output, str):
            buffer.close()
        # Remove a partial download left by a failure (after a success it was renamed).
        if temp_output is not None and os.path.exists(temp_output):
            os.remove(temp_output)
        if bar is not None:
            bar.close()


__all__ = ["download_with_progress"]
