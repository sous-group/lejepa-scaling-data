"""Stream and validate the physical source layout used by the training reader.

The continuity checks follow the full-catalog BVD index builder. No media is
decoded here. A source must occupy consecutive rows within a single shard.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from scripts.mixture_contract import SOURCE_DTYPE, sha256


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    os.replace(temporary, path)


class HashReader(io.RawIOBase):
    """Read ahead while hashing precisely the bytes consumed by Arrow."""

    def __init__(self, path):
        import hashlib

        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        self.pool = ThreadPoolExecutor(4)
        self.pending = deque()
        self.offset = 0
        self.buffer = b''
        self.digest = hashlib.sha256()
        self.bytes = 0
        for _ in range(4):
            self._prefetch()

    def _prefetch(self):
        if self.offset < self.size:
            count = min(32 << 20, self.size - self.offset)
            self.pending.append(self.pool.submit(self._read_at, self.offset, count))
            self.offset += count

    def _read_at(self, offset, count):
        chunks = []
        while count:
            value = os.pread(self.fd, count, offset)
            require(value, 'short metadata file read')
            chunks.append(value)
            offset += len(value)
            count -= len(value)
        return b''.join(chunks)

    def readable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.bytes
        chunks = []
        while size:
            if not self.buffer:
                if not self.pending:
                    break
                self.buffer = self.pending.popleft().result()
                self._prefetch()
            take = min(size, len(self.buffer))
            chunks.append(self.buffer[:take])
            self.buffer = self.buffer[take:]
            size -= take
        value = b''.join(chunks)
        self.digest.update(value)
        self.bytes += len(value)
        return value

    def readinto(self, target):
        value = self.read(len(target))
        target[:len(value)] = value
        return len(value)

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=True)
            os.close(self.fd)
        super().close()


def catalog_layout(path):
    path = Path(path).resolve()
    catalog = json.loads(path.read_text())
    shards = catalog['shards']
    require(0 < len(shards) <= 1 << 16, 'shard count exceeds the training index dtype')
    paths, covered = [], 0
    for item in shards:
        relative = Path(item['path'])
        resolved = (path.parent / relative).resolve()
        require(not relative.is_absolute() and resolved.is_relative_to(path.parent)
                and resolved.is_dir(), f'unsafe or missing shard: {relative}')
        require(item['global_start'] == covered and 0 < item['rows'] < 1 << 32,
                'invalid catalog row geometry')
        paths.append(str(resolved))
        covered += item['rows']
    require(covered == catalog['records'], 'catalog rows do not cover all records')
    require(0 < catalog['source_videos'] < 1 << 32, 'invalid source count')
    return catalog, paths


def source_batches(path, *, parents=False, block_size=32 << 20):
    """Yield (first-source records, parent IDs, first-blob lengths), in ID order."""
    path = Path(path).resolve()
    catalog, _ = catalog_layout(path)
    retained = (path.parent / catalog['retained_tsv']).resolve()
    require(retained.is_relative_to(path.parent), 'unsafe retained TSV path')
    stat = retained.stat()
    columns = ['source_selection_index', 'source_chunk_index', 'source_chunk_start_frame',
               'source_logical_frames_8fps', 'source_video_chunk_count', 'encoded_frames',
               'source_chunk_natural_frames', 'padding_frames', 'row_index', 'shard']
    if parents:
        columns.append('parent_video_id')
    types = {n: pa.string() if n in ('shard', 'parent_video_id') else pa.int64() for n in columns}
    shards = pa.array([s['path'] for s in catalog['shards']])
    starts = np.asarray([s['global_start'] for s in catalog['shards']])
    records = sources = 0
    previous = dict(source=-1, chunk=-1, frames=0, blobs=0, shard=-1, parent=b'')
    with HashReader(retained) as stream:
        reader = pacsv.open_csv(stream, read_options=pacsv.ReadOptions(block_size=block_size, use_threads=False),
                               parse_options=pacsv.ParseOptions(delimiter='\t'),
                               convert_options=pacsv.ConvertOptions(include_columns=columns, column_types=types))
        for batch in reader:
            arrays = {n: batch.column(n).to_numpy(zero_copy_only=False)
                      for n in columns if n not in ('shard', 'parent_video_id')}
            sid = pc.index_in(batch.column('shard'), value_set=shards).to_numpy(zero_copy_only=False)
            require(np.isfinite(sid).all(), 'unknown shard path')
            sid = sid.astype(np.int64)
            parent = None
            if parents:
                require(batch.column('parent_video_id').null_count == 0 and
                        pc.all(pc.match_substring_regex(batch.column('parent_video_id'), r'^[A-Za-z0-9_-]{11}$')).as_py(),
                        'BVD requires the original 11-character parent video IDs')
                parent = np.asarray(batch.column('parent_video_id').to_pylist(), dtype='S11')
            source, chunk = arrays['source_selection_index'], arrays['source_chunk_index']
            frames, blobs = arrays['source_logical_frames_8fps'], arrays['source_video_chunk_count']
            first = chunk == 0
            same = source == np.concatenate(([previous['source']], source[:-1]))
            prev_chunk = np.concatenate(([previous['chunk']], chunk[:-1]))
            prev_blobs = np.concatenate(([previous['blobs']], blobs[:-1]))
            require(np.all(np.where(same, chunk == prev_chunk + 1,
                                    (source == np.concatenate(([previous['source']], source[:-1])) + 1) & first)),
                    'source/chunk order or coverage changed')
            require(np.all(same | (source == 0) | (prev_chunk + 1 == prev_blobs)), 'truncated source')
            continuity = [('frames', frames), ('blobs', blobs), ('shard', sid)]
            if parents:
                continuity.append(('parent', parent))
            for name, values in continuity:
                prev = np.concatenate((np.asarray([previous[name]], dtype=values.dtype), values[:-1]))
                require(np.all(~same | (values == prev)), 'source metadata changes between chunks: ' + name)
                previous[name] = values[-1]
            require(np.all((frames > 0) & (frames < 1 << 32) & (blobs < 1 << 16)), 'source index dtype overflow')
            require(np.all((chunk >= 0) & (chunk < blobs)), 'invalid chunk index')
            require(np.all(blobs == 1 + np.maximum(0, (frames - 96 + 63) // 64)), 'invalid blob layout')
            require(np.all(arrays['source_chunk_start_frame'] == chunk * 64), 'missing/overlapping source frames')
            encoded = np.where(chunk == blobs - 1, frames - chunk * 64, 64)
            require(np.all((encoded > 0) & (encoded <= 96)) and np.array_equal(encoded, arrays['encoded_frames'])
                    and np.array_equal(encoded, arrays['source_chunk_natural_frames']) and not arrays['padding_frames'].any(),
                    'encoded frame coverage or padding changed')
            global_rows = np.arange(records, records + len(batch))
            require(np.array_equal(sid, np.searchsorted(starts, global_rows, side='right') - 1)
                    and np.array_equal(arrays['row_index'], global_rows - starts[sid]), 'catalog row geometry mismatch')
            require(np.array_equal(source[first], np.arange(sources, sources + first.sum())), 'source coverage mismatch')
            result = np.empty(int(first.sum()), dtype=SOURCE_DTYPE)
            result['source'], result['shard'], result['row'] = source[first], sid[first], arrays['row_index'][first]
            result['frames'], result['blobs'] = frames[first], blobs[first]
            sources += len(result)
            records += len(batch)
            previous.update(source=int(source[-1]), chunk=int(chunk[-1]))
            yield result, parent[first] if parents else None, encoded[first]
        require(previous['chunk'] + 1 == previous['blobs'], 'truncated last source')
        require(records == catalog['records'] and sources == catalog['source_videos'], 'incomplete catalog scan')
        require(stream.bytes == stat.st_size and stream.digest.hexdigest() == catalog['retained_tsv_sha256'],
                'retained TSV hash mismatch')
        require(retained.stat().st_mtime_ns == stat.st_mtime_ns, 'retained TSV changed during scan')
