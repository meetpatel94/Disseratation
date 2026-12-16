"""GestureForge translation service.

Offline phrasebook handles common sign-language phrases immediately (including
all curated Gujarati and Hindi studio sentences) without external requests.
Unknown sentences use a resilient multi-provider online chain with caching,
explicit HTTP timeouts, and per-provider rate-limit cooldowns:

1. Google Translate JSON endpoint (``translate.googleapis.com/translate_a/single``)
2. MyMemory Translation API (``api.mymemory.translated.net/get``)
3. ``deep_translator.GoogleTranslator`` (optional fallback when installed)
"""
import html
import json
import os
import re
import threading
import time
from typing import Callable, Dict, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from services.logging_service import logger
from services.offline_phrases import OFFLINE_PHRASES

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    requests = None
    HAS_REQUESTS = False

try:
    from deep_translator import GoogleTranslator
    HAS_GOOGLE = True
except ImportError:
    GoogleTranslator = None
    HAS_GOOGLE = False


_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_GOOGLE_GTX_URL = "https://translate.googleapis.com/translate_a/single"
_MYMEMORY_URL = "https://api.mymemory.translated.net/get"
_MYMEMORY_WARNINGS = (
    "MYMEMORY WARNING",
    "QUERY LENGTH LIMIT EXCEEDED",
    "PLEASE SELECT TWO DISTINCT LANGUAGES",
    "INVALID LANGUAGE PAIR",
    "NO QUERY SPECIFIED",
)


class _ProviderRateLimitedError(RuntimeError):
    """Raised when an upstream provider signals rate limiting or blocking."""


class TranslationService:
    _instance = None
    _instance_lock = threading.Lock()
    RATE_LIMIT_COOLDOWN_SECONDS = 60.0
    REQUEST_CONNECT_TIMEOUT = 3.0
    REQUEST_READ_TIMEOUT = 4.0

    def __new__(cls):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialize()
            return cls._instance

    def _initialize(self):
        self.cache: Dict[Tuple[str, str], str] = {}
        self.cache_lock = threading.Lock()
        self.provider_cooldowns: Dict[str, float] = {}
        self._session_local = threading.local()
        self.lang_codes = {
            "english": "en", "en": "en", "hindi": "hi", "hi": "hi",
            "gujarati": "gu", "gu": "gu", "marathi": "mr", "mr": "mr",
            "bengali": "bn", "bn": "bn", "tamil": "ta", "ta": "ta",
            "telugu": "te", "te": "te", "punjabi": "pa", "pa": "pa",
            "spanish": "es", "es": "es", "french": "fr", "fr": "fr",
            "german": "de", "de": "de", "arabic": "ar", "ar": "ar",
            "japanese": "ja", "ja": "ja", "chinese": "zh-CN", "zh-cn": "zh-CN",
        }
        self.mymemory_codes = {
            "hi": "hi-IN",
            "gu": "gu-IN",
            "mr": "mr-IN",
            "bn": "bn-IN",
            "ta": "ta-IN",
            "te": "te-IN",
            "pa": "pa-IN",
            "es": "es-ES",
            "fr": "fr-FR",
            "de": "de-DE",
            "ar": "ar-SA",
            "ja": "ja-JP",
            "zh-CN": "zh-CN",
        }
        # Offline phrasebook covering common greetings and all PHRASE_CORPUS sentences.
        self.phrases = OFFLINE_PHRASES

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.replace("\u2019", "'").replace("\u2018", "'")
        text = text.casefold().strip()
        text = re.sub(r"[^\w\s']", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def reset_cooldowns(self) -> None:
        with self.cache_lock:
            self.provider_cooldowns.clear()

    def _is_on_cooldown(self, provider_name: str) -> bool:
        with self.cache_lock:
            until = self.provider_cooldowns.get(provider_name, 0.0)
            if until <= 0.0:
                return False
            if time.monotonic() >= until:
                self.provider_cooldowns.pop(provider_name, None)
                return False
            return True

    def _mark_rate_limited(self, provider_name: str) -> None:
        with self.cache_lock:
            self.provider_cooldowns[provider_name] = (
                time.monotonic() + self.RATE_LIMIT_COOLDOWN_SECONDS
            )

    @staticmethod
    def _looks_rate_limited(exc: Exception) -> bool:
        if isinstance(exc, _ProviderRateLimitedError):
            return True
        if type(exc).__name__ == "TooManyRequests":
            return True
        msg = str(exc).lower()
        return "429" in msg or "too many requests" in msg

    def _get_session(self):
        session = getattr(self._session_local, "session", None)
        if session is None:
            session = requests.Session()
            self._session_local.session = session
        return session

    def _http_get(self, url: str, params: Dict[str, str]) -> Tuple[int, str]:
        headers = {
            "User-Agent": _USER_AGENT,
            "Accept": "application/json, text/plain, */*",
        }
        if HAS_REQUESTS and requests is not None:
            response = self._get_session().get(
                url,
                params=params,
                headers=headers,
                timeout=(self.REQUEST_CONNECT_TIMEOUT, self.REQUEST_READ_TIMEOUT),
            )
            return response.status_code, response.text

        query = urlencode(params)
        req = Request(f"{url}?{query}", headers=headers)
        try:
            with urlopen(req, timeout=self.REQUEST_READ_TIMEOUT) as response:
                status = getattr(response, "status", 200)
                body = response.read().decode("utf-8", errors="replace")
                return status, body
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return exc.code, body

    def _translate_google_gtx(self, text: str, target_code: str) -> str:
        status, body = self._http_get(
            _GOOGLE_GTX_URL,
            {
                "client": "gtx",
                "sl": "en",
                "tl": target_code,
                "dt": "t",
                "q": text,
            },
        )
        if status in (403, 429):
            raise _ProviderRateLimitedError(f"HTTP {status}")
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")
        if "<html" in body[:200].lower():
            raise _ProviderRateLimitedError("HTML block or CAPTCHA response")

        data = json.loads(body)
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            raise ValueError("Unexpected Google GTX payload")

        parts = [
            segment[0]
            for segment in data[0]
            if isinstance(segment, list) and segment and isinstance(segment[0], str)
        ]
        translated = "".join(parts).strip()
        if not translated:
            raise ValueError("Google GTX returned empty translation")
        return translated

    @staticmethod
    def _clean_mymemory_candidate(value: object) -> Optional[str]:
        cleaned = html.unescape(str(value or "")).strip()
        if not cleaned:
            return None
        upper = cleaned.upper()
        if "MYMEMORY WARNING" in upper:
            raise _ProviderRateLimitedError("MyMemory quota warning")
        if any(marker in upper for marker in _MYMEMORY_WARNINGS):
            return None
        return cleaned

    def _translate_mymemory(self, text: str, target_code: str) -> str:
        mymemory_target = self.mymemory_codes.get(target_code)
        if not mymemory_target or len(text.encode("utf-8")) > 500:
            return ""

        params = {
            "q": text,
            "langpair": f"en|{mymemory_target}",
        }
        email = os.environ.get("MYMEMORY_EMAIL", "").strip()
        if email:
            params["de"] = email

        status, body = self._http_get(_MYMEMORY_URL, params)
        if status in (403, 429):
            raise _ProviderRateLimitedError(f"HTTP {status}")
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")

        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("Unexpected MyMemory payload")

        response_status = data.get("responseStatus")
        if response_status is not None and str(response_status) != "200":
            if str(response_status) == "429":
                raise _ProviderRateLimitedError(f"MyMemory status {response_status}")
            raise RuntimeError(f"MyMemory status {response_status}")

        response_data = data.get("responseData")
        if isinstance(response_data, dict):
            candidate = self._clean_mymemory_candidate(response_data.get("translatedText"))
            if candidate:
                return candidate

        matches = data.get("matches")
        if isinstance(matches, list):
            for match in matches:
                if not isinstance(match, dict):
                    continue
                candidate = self._clean_mymemory_candidate(match.get("translation"))
                if candidate:
                    return candidate

        return ""

    def _translate_google_deep_translator(self, text: str, target_code: str) -> str:
        if not HAS_GOOGLE or GoogleTranslator is None:
            return ""
        translated = GoogleTranslator(source="en", target=target_code).translate(text)
        return str(translated or "").strip()

    def _online_providers(self) -> Tuple[Tuple[str, Callable[[str, str], str]], ...]:
        return (
            ("google_gtx", self._translate_google_gtx),
            ("mymemory", self._translate_mymemory),
            ("google", self._translate_google_deep_translator),
        )

    def translate_text(self, text: str, target_lang: str) -> Tuple[bool, str, str]:
        text = str(text or "").strip()
        if not text:
            return True, "", ""

        target_code = self.lang_codes.get(str(target_lang).lower().strip())
        if not target_code:
            return False, "", f"Unsupported target language: {target_lang}"
        if target_code == "en":
            return True, text, ""

        normalized = self._normalize(text)
        cache_key = (text, target_code)
        with self.cache_lock:
            cached = self.cache.get(cache_key)
        if cached:
            return True, cached, "cache"

        # Offline exact-phrase match: no network, no API quota, instant response.
        phrase = self.phrases.get(target_code, {}).get(normalized)
        if phrase:
            return True, phrase, "offline phrasebook"

        attempted = 0
        rate_limited = 0
        skipped_cooldown = 0

        for provider_name, provider_fn in self._online_providers():
            if provider_name == "google" and (not HAS_GOOGLE or GoogleTranslator is None):
                continue
            if self._is_on_cooldown(provider_name):
                skipped_cooldown += 1
                continue

            attempted += 1
            try:
                translated = str(provider_fn(text, target_code) or "").strip()
            except Exception as exc:
                if self._looks_rate_limited(exc):
                    rate_limited += 1
                    self._mark_rate_limited(provider_name)
                    logger.warning(
                        "Online translation provider %s rate-limited (%s): %s: %s",
                        provider_name,
                        target_code,
                        type(exc).__name__,
                        exc,
                    )
                else:
                    logger.warning(
                        "Online translation provider %s failed (%s): %s: %s",
                        provider_name,
                        target_code,
                        type(exc).__name__,
                        exc,
                    )
                continue

            if translated:
                with self.cache_lock:
                    if len(self.cache) >= 512:
                        self.cache.pop(next(iter(self.cache)))
                    self.cache[cache_key] = translated
                return True, translated, provider_name

        if rate_limited > 0 or (attempted == 0 and skipped_cooldown > 0):
            return (
                False,
                "",
                "Online translation is temporarily rate-limited. Common phrases still work offline; please retry shortly.",
            )
        return (
            False,
            "",
            "Online translation is currently unavailable. Common phrases still work offline.",
        )


translation_service = TranslationService()
