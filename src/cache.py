import hashlib
import json
import time
from typing import Optional

import redis


class CacheManager:
    def __init__(self, url: str, ttl_seconds: int = 86400):
        self.ttl_seconds = ttl_seconds
        self.cache_version = "v2"
        self.response_prefix = "rag_response:"
        self.history_prefix = "history:"
        self.session_index_key = "history_sessions"
        self.session_meta_prefix = "history_meta:"
        self._error: Optional[str] = None
        try:
            self.client = redis.from_url(url, decode_responses=True)
            self.client.ping()
        except redis.RedisError as exc:
            self.client = None
            self._error = str(exc)

    @property
    def is_available(self) -> bool:
        return self.client is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

    def cache_response(self, query: str, context: str, payload: str) -> str:
        if not self.is_available:
            return ""

        key = self._build_key(query, context)
        try:
            self.client.setex(key, self.ttl_seconds, payload)
        except redis.RedisError:
            return ""
        return key

    def get_cached_response(self, query: str, context: str) -> Optional[str]:
        if not self.is_available:
            return None

        key = self._build_key(query, context)
        try:
            return self.client.get(key)
        except redis.RedisError:
            return None

    def append_history(self, session_id: str, role: str, message: str):
        if not self.is_available:
            return

        key = f"{self.history_prefix}{session_id}"
        entry = json.dumps({"role": role, "message": message})
        try:
            self.client.rpush(key, entry)
            self.client.expire(key, self.ttl_seconds)
        except redis.RedisError:
            return

    def fetch_history(self, session_id: str) -> list[dict]:
        if not self.is_available:
            return []

        key = f"{self.history_prefix}{session_id}"
        try:
            raw = self.client.lrange(key, 0, -1)
        except redis.RedisError:
            return []
        return [json.loads(item) for item in raw]

    def register_session(self, session_id: str, label: Optional[str] = None):
        if not self.is_available:
            return

        timestamp = time.time()
        try:
            self.client.zadd(self.session_index_key, {session_id: timestamp})
            meta_key = f"{self.session_meta_prefix}{session_id}"
            metadata = {"last_touched": timestamp}
            if label:
                metadata["label"] = label
            self.client.hset(meta_key, mapping=metadata)
        except redis.RedisError:
            return

    def list_sessions(self, limit: int = 10) -> list[dict]:
        if not self.is_available:
            return []

        try:
            raw = self.client.zrevrange(
                self.session_index_key, 0, limit - 1, withscores=True
            )
        except redis.RedisError:
            return []

        sessions = []
        for session_id, score in raw:
            meta_key = f"{self.session_meta_prefix}{session_id}"
            meta = self.client.hgetall(meta_key) or {}
            label = meta.get("label") or ""
            sessions.append(
                {
                    "session_id": session_id,
                    "label": label,
                    "last_touched": float(score),
                }
            )
        return sessions

    def get_session_label(self, session_id: str) -> str:
        if not self.is_available:
            return ""

        meta_key = f"{self.session_meta_prefix}{session_id}"
        try:
            meta = self.client.hgetall(meta_key) or {}
        except redis.RedisError:
            return ""
        return meta.get("label", "")

    def _build_key(self, query: str, context: str) -> str:
        sentinel = f"{self.cache_version}|{query}|{context}"
        digest = hashlib.sha256(sentinel.encode("utf-8")).hexdigest()
        return f"{self.response_prefix}{digest}"
