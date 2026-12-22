"""Cache manager for agent_engine.

Thread-safe, process-safe cache for search results and fetched URL content.

Key properties:
- A single lock file (.cache.lock) serialises cross-process writes via fcntl.
- Every write goes through an atomic temp-file + os.replace() sequence so
  concurrent readers always see a complete, consistent JSON file.
- save_caches() merges the current on-disk state into memory (disk ∪ memory,
  memory wins) before persisting, so parallel workers never overwrite each
  other's entries.
- A url_cache.json of url_compact_max_bytes or more is never rewritten. Saves
  append only the new entries to url_cache.log.jsonl, one {"k": url, "v": text}
  per line, and loading reads url_cache.json and then the log. Rewriting a
  multi-GB JSON after every URL batch took minutes each time. Below the limit
  saves rewrite url_cache.json as before and fold the log back into it.
"""

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from typing import Any


class CacheManager:
    """Thread-safe, process-safe cache for web search results and fetched URL content.

    Uses a single ``fcntl`` lock file to serialize cross-process writes and
    atomic ``os.replace()`` for every JSON write, so concurrent readers always
    see a complete, consistent file.

    Cache layout on disk::

        <cache_dir>/<provider>/<dataset_name>/
            search_cache.json   – query → list[dict] (Serper/Tavily raw results)
            url_cache.json      – url   → str (full page text, Serper only)
            .cache.lock         – empty sentinel for fcntl locking

    Attributes:
        search_cache: In-memory search results cache (query → list[dict]).
        url_cache: In-memory URL content cache (url → str).
    """

    # url_cache.json at or above this size is append-only (see the module docstring).
    url_compact_max_bytes = 256 * 1024 * 1024

    def __init__(
        self,
        cache_dir: str = './cache',
        web_tool_provider: str = 'serper',
        dataset_name: str = 'default',
    ):
        """Initialize and load existing caches from disk.

        Args:
            cache_dir: Root cache directory.
            web_tool_provider: Search provider name (``"serper"`` or ``"tavily"``).
                               Used to namespace cache files so provider caches
                               don't collide.
            dataset_name: Dataset identifier for further namespacing within the
                          provider directory (e.g. ``"gaia_validation"``).
        """
        self.cache_dir = cache_dir
        self.web_tool_provider = web_tool_provider
        self.dataset_name = dataset_name

        # Web tool cache: cache_dir/provider/dataset_name
        self.provider_cache_dir = os.path.join(cache_dir, web_tool_provider, dataset_name)

        self.search_cache_path = os.path.join(self.provider_cache_dir, 'search_cache.json')
        self.url_cache_path = os.path.join(self.provider_cache_dir, 'url_cache.json')
        self.url_log_path = os.path.join(self.provider_cache_dir, 'url_cache.log.jsonl')
        # Single lock for both files to avoid deadlocks and cross-file races.
        self._lock_path = os.path.join(self.provider_cache_dir, '.cache.lock')
        self._initialize_cache()

    def _initialize_cache(self) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.provider_cache_dir, exist_ok=True)
        # Ensure lock file exists.
        try:
            open(self._lock_path, 'a', encoding='utf-8').close()
        except Exception:
            # If we can't create the lock file, proceed without hard-failing;
            # writes may become unsafe, but the run can continue.
            pass
        self.search_cache = self._load_cache(self.search_cache_path)
        self.url_cache = {}
        self._url_disk_keys: set = set()
        self._url_log_pos = (None, 0)  # (inode, bytes read) of the log
        with self._locked(shared=True):
            self.url_cache.update(self._load_cache_unlocked(self.url_cache_path))
            self._read_url_log(overwrite=True)
        self._url_disk_keys = set(self.url_cache)

    @staticmethod
    def _normalize_search_results(value: Any) -> list:
        """Ensure search cache value is always a list of dicts (Serper result shape).

        Cache files may come from other tools or older versions; normalizing on
        load guarantees the rest of the code sees list[dict] per query.
        """
        if not isinstance(value, list):
            return []
        return [r for r in value if isinstance(r, dict)]

    def _load_cache(self, path: str) -> dict:
        # Reading is safe even without locks thanks to atomic replace on writes,
        # but we still prefer a shared lock if available for consistency.
        if not os.path.exists(path):
            return {}
        try:
            with self._locked(shared=True):
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            if path == self.search_cache_path:
                data = {k: self._normalize_search_results(v) for k, v in data.items()}
            return data
        except Exception:
            # If the file is temporarily unreadable/corrupt (e.g. external edit),
            # fall back to empty cache rather than crashing the run.
            return {}

    @contextmanager
    def _locked(self, shared: bool):
        """Cross-process file lock on a single lock file.

        - shared=True  → multiple readers allowed simultaneously
        - shared=False → exclusive writer; blocks until all readers release
        """
        try:
            lock_f = open(self._lock_path, 'r+', encoding='utf-8')
        except Exception:
            # Best-effort fallback if lock file can't be opened.
            yield
            return

        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            finally:
                lock_f.close()

    def _atomic_write_json(self, path: str, data: dict) -> None:
        """Write JSON atomically: write to a temp file, then os.replace().

        Concurrent readers always see either the old or the new file, never a
        partially-written one.
        """
        dir_name = os.path.dirname(path) or '.'
        fd, tmp_path = tempfile.mkstemp(
            prefix=os.path.basename(path) + '.', suffix='.tmp', dir=dir_name
        )
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as tmp_f:
                json.dump(data, tmp_f, ensure_ascii=False, indent=2)
                tmp_f.flush()
                os.fsync(tmp_f.fileno())
            os.replace(tmp_path, path)
        finally:
            # Clean up temp file if replace() didn't happen.
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except Exception:
                pass

    def _save_cache(self, path: str, cache: dict, normalize: bool = False) -> None:
        """Persist a single cache to disk.

        Acquires an exclusive lock, merges on-disk with in-memory (memory wins),
        atomically writes, and refreshes the in-memory dict. Caller ensures path
        and cache are the correct pair (search vs url).
        """
        with self._locked(shared=False):
            disk = self._load_cache_unlocked(path)
            disk.update(cache)
            if normalize and path == self.search_cache_path:
                disk = {k: self._normalize_search_results(v) for k, v in disk.items()}
            self._atomic_write_json(path, disk)
            cache.clear()
            cache.update(disk)

    def save_search_cache(self) -> None:
        """Persist only search_cache. Use when only search results changed."""
        self._save_cache(self.search_cache_path, self.search_cache, normalize=True)

    def save_url_cache(self) -> None:
        """Persist only url_cache. Use when only fetched URLs changed."""
        with self._locked(shared=False):
            self._save_url_cache_locked()

    @staticmethod
    def _parse_log(data: bytes):
        """(url, text) pairs of complete log lines; unreadable lines are skipped."""
        for line in data.splitlines():
            try:
                rec = json.loads(line)
                yield rec['k'], rec['v']
            except Exception:
                continue

    def _read_url_log(self, overwrite: bool) -> None:
        """Merge log lines not read yet into url_cache. Caller holds a lock.

        overwrite=False keeps the in-memory value on a conflict (memory wins).
        A torn last line (a writer died mid-line) is left unread; the next
        appender ends it with a newline, which makes it an unreadable line.
        """
        try:
            st = os.stat(self.url_log_path)
        except OSError:
            self._url_log_pos = (None, 0)
            return
        ino, pos = self._url_log_pos
        if ino != st.st_ino or st.st_size < pos:
            pos = 0  # another process folded the log in and started a new one
        with open(self.url_log_path, 'rb') as f:
            f.seek(pos)
            data = f.read()
        end = data.rfind(b'\n') + 1
        for key, value in self._parse_log(data[:end]):
            if overwrite or key not in self.url_cache:
                self.url_cache[key] = value
            self._url_disk_keys.add(key)
        self._url_log_pos = (st.st_ino, pos + end)

    def _save_url_cache_locked(self) -> None:
        """Persist url_cache. Caller holds the exclusive lock."""
        try:
            base_size = os.path.getsize(self.url_cache_path)
        except OSError:
            base_size = 0

        if base_size < self.url_compact_max_bytes:
            # Small: rewrite url_cache.json with disk ∪ log ∪ memory, then drop the log.
            disk = self._load_cache_unlocked(self.url_cache_path)
            if os.path.exists(self.url_log_path):
                with open(self.url_log_path, 'rb') as f:
                    disk.update(self._parse_log(f.read()))
            disk.update(self.url_cache)
            self._atomic_write_json(self.url_cache_path, disk)
            if os.path.exists(self.url_log_path):
                os.remove(self.url_log_path)
            self.url_cache.clear()
            self.url_cache.update(disk)
            self._url_disk_keys = set(disk)
            self._url_log_pos = (None, 0)
            return

        # Large: pull in other processes' new lines, then append only our new entries.
        self._read_url_log(overwrite=False)
        new = {k: v for k, v in self.url_cache.items() if k not in self._url_disk_keys}
        if not new:
            return
        with open(self.url_log_path, 'a+b') as f:
            f.seek(0, os.SEEK_END)
            chunks = []
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b'\n':
                    chunks.append(b'\n')
            for k, v in new.items():
                chunks.append(json.dumps({'k': k, 'v': v}, ensure_ascii=False).encode('utf-8') + b'\n')
            f.seek(0, os.SEEK_END)
            f.write(b''.join(chunks))
            f.flush()
            os.fsync(f.fileno())
        self._url_disk_keys.update(new)
        st = os.stat(self.url_log_path)
        self._url_log_pos = (st.st_ino, st.st_size)

    def save_caches(self) -> None:
        """Persist both caches to disk.

        Acquires an exclusive lock, re-reads the on-disk state, merges it with
        the in-memory state (memory wins on conflicts), and atomically writes
        both files. In-memory dicts are then updated to reflect the merged
        state so subsequent calls remain consistent.
        """
        with self._locked(shared=False):
            disk_search = self._load_cache_unlocked(self.search_cache_path)

            # disk ← disk ∪ memory (memory wins)
            disk_search.update(self.search_cache)
            self._atomic_write_json(self.search_cache_path, disk_search)

            # Refresh in-memory dicts to include any concurrent writers' additions.
            self.search_cache.clear()
            self.search_cache.update(disk_search)
            self._save_url_cache_locked()

    def _load_cache_unlocked(self, path: str) -> dict:
        """Load JSON without acquiring a lock (caller must already hold one)."""
        if not os.path.exists(path):
            return {}
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if path == self.search_cache_path:
                data = {k: self._normalize_search_results(v) for k, v in data.items()}
            return data
        except Exception:
            return {}
