"""Bounded seekable HTTP ranges with entity-bound, verified resumable blocks.

Callers resolve and allowlist URLs before constructing this internal reader.
Credentials remain transient. Local block digests detect cache corruption; a
partial acquisition is never represented as a whole-object SHA-256 verification.
"""

from hashlib import sha256
import errno
import io
import json
from pathlib import Path
import re
import time
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit, urlunsplit
import os


class RangeReader(io.RawIOBase):

    def __init__(
        self,
        client,
        href,
        cache,
        *,
        byte_budget=64 * 1024**2,
        expected_size=None,
        require_etag=True,
        block_bytes=65536,
        check=lambda: None,
        object_name="approved-object.tif",
    ):
        if not isinstance(object_name, str) or not re.fullmatch(
            r"approved-object(?:-[a-f0-9]{32})?\.tif", object_name
        ):
            raise ValueError("Invalid internal range object name.")
        super().__init__()
        self.name = object_name
        self.mode = "rb"
        self.client = client
        self.href = href
        self.position = 0
        self.check = check
        if block_bytes not in (65536, 262144, 1048576):
            raise ValueError('Unsupported bounded range block size.')
        self.block_bytes = block_bytes
        self.transferred = 0
        self.cached = 0
        self.used = {}
        self.budget = byte_budget
        self.deadline = time.monotonic() + 180
        u = urlsplit(href)
        if (
            u.scheme != 'https'
            or u.username
            or u.password
            or u.fragment
            or not u.netloc
        ):
            raise ValueError('Range source must be a resolved HTTPS object.')
        self.public_href = urlunsplit((u.scheme, u.netloc, u.path, '', ''))
        with client.stream(
            'GET',
            href,
            headers={'Range': 'bytes=0-0', 'Accept-Encoding': 'identity'},
            follow_redirects=False,
        ) as response:
            header = response.headers.get('content-range', '')
            match = re.fullmatch(r'bytes 0-0/([0-9]{1,12})', header)
            if response.status_code != 206 or match is None:
                raise ValueError('Source must honor exact HTTP byte ranges.')
            self.size = int(match[1])
            self.etag = response.headers.get('etag')
            if not 0 < self.size <= 16 * 1024**3 or (
                expected_size is not None and self.size != expected_size
            ):
                raise ValueError(
                    'Source object size differs from its pinned identity or budget.'
                )
            if require_etag and (
                self.etag is None
                or not re.fullmatch(r'"[^"\r\n]{1,200}"', self.etag)
            ):
                raise ValueError(
                    'Operational range acquisition requires a strong ETag.'
                )
            data = self._body(response, 1)
            if len(data) != 1:
                raise ValueError('Incomplete range identity response.')
        self.key = sha256(
            (
                self.public_href
                + '\n'
                + str(self.etag)
                + '\n'
                + str(self.size)
                + '\n'
                + str(block_bytes)
            ).encode()
        ).hexdigest()
        self.root = Path(cache) / self.key
        self.root.mkdir(parents=True, exist_ok=True)
        self.require_etag = require_etag

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError('Invalid range seek mode.')
        value = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.size + offset
        )
        if type(value) is not int or not 0 <= value <= self.size:
            raise ValueError('Range seek exceeds object bounds.')
        self.position = value
        return value

    def _body(self, response, expected):
        if (
            response.headers.get('content-encoding', 'identity').lower()
            != 'identity'
        ):
            raise ValueError('Encoded range responses are unsafe.')
        chunks = []
        total = 0
        for block in response.iter_raw():
            self.check()
            total += len(block)
            self.transferred += len(block)
            if (
                total > expected
                or self.transferred > self.budget
                or time.monotonic() > self.deadline
            ):
                raise ValueError(
                    'Range response exceeded its bounded transfer budget.'
                )
            chunks.append(block)
        if total != expected:
            raise ValueError('Truncated byte-range response.')
        return b''.join(chunks)

    def _block(self, start):
        self.check()
        if time.monotonic() > self.deadline:
            raise ValueError('Range decoding exceeded its time budget.')
        end = min(start + self.block_bytes, self.size)
        length = end - start
        folder = self.root / str(start)
        if folder.is_dir():
            try:
                meta = json.loads((folder / 'identity.json').read_text())
                data = (folder / 'data.bin').read_bytes()
                if (
                    meta
                    != {
                        'start': start,
                        'end': end,
                        'sha256': sha256(data).hexdigest(),
                    }
                    or len(data) != length
                ):
                    raise ValueError('Persistent range cache is corrupt.')
            except (
                OSError,
                TypeError,
                KeyError,
                json.JSONDecodeError,
            ) as error:
                raise ValueError(
                    'Persistent range cache is incomplete.'
                ) from error
            self.cached += length
        else:
            if (
                len(list(self.root.iterdir())) * self.block_bytes
                >= 256 * 1024**2
            ):
                raise ValueError('Per-object range cache exceeds 256 MiB.')
            headers = {
                'Range': f'bytes={start}-{end-1}',
                'Accept-Encoding': 'identity',
            }
            if self.etag:
                headers['If-Match'] = self.etag
            # Bounded retry retains only complete entity-verified blocks.
            for attempt in range(3):
                response_context = self.client.stream(
                    'GET', self.href, headers=headers, follow_redirects=False
                )
                response = response_context.__enter__()
                if response.status_code not in (429, 503, 504):
                    break
                response_context.__exit__(None, None, None)
                retry = response.headers.get('retry-after', str(attempt + 1))
                if attempt == 2 or not retry.isdecimal() or int(retry) > 5:
                    raise ValueError(
                        'Source rate limited range acquisition; verified blocks retained for resume.'
                    )
                time.sleep(int(retry))
            try:
                if (
                    response.status_code != 206
                    or response.headers.get('content-range')
                    != f'bytes {start}-{end-1}/{self.size}'
                ):
                    raise ValueError(
                        'Source ignored or changed the requested range: '
                        + str(response.status_code)
                        + ' '
                        + response.headers.get('content-range', '')[:100]
                    )
                if response.headers.get('etag') != self.etag:
                    raise ValueError(
                        'Source entity changed during range acquisition.'
                    )
                data = self._body(response, length)
            finally:
                response_context.__exit__(None, None, None)
            meta = {
                'start': start,
                'end': end,
                'sha256': sha256(data).hexdigest(),
            }
            with TemporaryDirectory(prefix='.range-', dir=self.root) as tmp:
                path = Path(tmp)
                (path / 'data.bin').write_bytes(data)
                (path / 'identity.json').write_text(
                    json.dumps(meta, sort_keys=True)
                )
                try:
                    os.rename(path, folder)
                except OSError as error:
                    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                        raise
                    other = (folder / 'data.bin').read_bytes()
                    if other != data:
                        raise ValueError(
                            'Concurrent range cache publication conflicts.'
                        )
        self.used[start] = meta
        return data

    def read(self, size=-1):
        self.check()
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if size > 32 * 1024**2:
            raise ValueError('Decoder requested an unbounded object read.')
        result = []
        remaining = size
        while remaining:
            start = self.position // self.block_bytes * self.block_bytes
            block = self._block(start)
            offset = self.position - start
            n = min(remaining, len(block) - offset)
            if n <= 0:
                raise ValueError('Decoder range failed to make progress.')
            result.append(block[offset : offset + n])
            self.position += n
            remaining -= n
        return b''.join(result)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def opener(self, path, mode='rb'):
        # GDAL probes size/existence with short-lived handles. Each handle owns
        # its cursor and closing a probe must not close the entity/cache owner.
        if path != self.name or mode not in ('r', 'rb'):
            raise FileNotFoundError(path)
        return _RangeView(self)

    def receipt(self):
        return dict(
            href=self.public_href,
            strong_etag=self.etag,
            object_bytes=self.size,
            transferred_bytes=self.transferred,
            cached_read_bytes=self.cached,
            range_blocks=[self.used[k] for k in sorted(self.used)],
            whole_object_sha256=None,
            identity_scope='Verified ranges of one HTTP entity; not a whole-file checksum.',
        )


class _RangeView(io.RawIOBase):

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self._checkClosed()
        if whence not in (0, 1, 2):
            raise ValueError('Invalid range seek mode.')
        value = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.owner.size + offset
        )
        if type(value) is not int or not 0 <= value <= self.owner.size:
            raise ValueError('Range seek exceeds object bounds.')
        self.position = value
        return value

    def read(self, size=-1):
        self._checkClosed()
        self.owner.seek(self.position)
        data = self.owner.read(size)
        self.position += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)
