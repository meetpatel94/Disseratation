"""Translation service for the Sign Language Studio.

Common phrases are translated locally first. For open-ended text, the service
uses a provider chain rather than relying on Google's unofficial endpoint:
optional self-hosted LibreTranslate, MyMemory, then Google Translate as a final
compatibility fallback. Successful results are cached so sign-by-sign editing
does not repeatedly spend provider quota on the same text.
"""

import html
import json
import os
import re
import threading
from typing import Dict, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from services.content_safety_service import CONTENT_BLOCKED_MESSAGE, content_safety_service
from services.logging_service import logger

try:
    from deep_translator import GoogleTranslator
    HAS_GOOGLE = True
except ImportError:
    GoogleTranslator = None
    HAS_GOOGLE = False


class TranslationService:
    _instance = None
    _instance_lock = threading.Lock()

    def __new__(cls):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialize()
            return cls._instance

    def _initialize(self):
        self.cache: Dict[Tuple[str, str], str] = {}
        self.cache_lock = threading.Lock()
        self.lang_codes = {
            "english": "en", "en": "en", "hindi": "hi", "hi": "hi",
            "gujarati": "gu", "gu": "gu", "marathi": "mr", "mr": "mr",
            "bengali": "bn", "bn": "bn", "tamil": "ta", "ta": "ta",
            "telugu": "te", "te": "te", "punjabi": "pa", "pa": "pa",
            "spanish": "es", "es": "es", "french": "fr", "fr": "fr",
            "german": "de", "de": "de", "arabic": "ar", "ar": "ar",
            "japanese": "ja", "ja": "ja", "chinese": "zh-CN", "zh-cn": "zh-CN",
        }
        # Offline exact-phrase match: these translations never call an online
        # provider and continue working when the network is down or rate-limited.
        self.phrases = {
            "gu": {
                "hi": "હાય", "hello": "નમસ્તે", "hi how are you": "હાય, તમે કેમ છો?",
                "hello how are you": "નમસ્તે, તમે કેમ છો?", "how are you": "તમે કેમ છો?",
                "i am fine": "હું મજામાં છું.", "i'm fine": "હું મજામાં છું.",
                "thank you": "આભાર.", "thanks": "આભાર.", "good morning": "સુપ્રભાત.",
                "good afternoon": "શુભ બપોર.", "good evening": "શુભ સાંજ.",
                "good night": "શુભ રાત્રિ.", "what is your name": "તમારું નામ શું છે?",
                "my name is": "મારું નામ છે.", "where are you": "તમે ક્યાં છો?",
                "why are you late": "તમને મોડું કેમ થયું?",
                "i love you": "હું તને પ્રેમ કરું છું.", "please help me": "કૃપા કરીને મને મદદ કરો.",
                "help me": "મને મદદ કરો.", "sorry": "માફ કરશો.", "yes": "હા.",
                "no": "ના.", "welcome": "આવકાર છે.", "goodbye": "આવજો.",
                "i need water": "મને પાણી જોઈએ છે.", "i am happy": "હું ખુશ છું.",
                "i am sad": "હું દુઃખી છું.", "see you later": "ફરી મળીશું.",
                "i don't understand": "મને સમજાતું નથી.", "where is the bathroom": "શૌચાલય ક્યાં છે?",
                "what time is it": "કેટલા વાગ્યા છે?", "how much is this": "આ કેટલાનું છે?",
            },
            "hi": {
                "hi": "नमस्ते", "hello": "नमस्ते", "hi how are you": "नमस्ते, आप कैसे हैं?",
                "hello how are you": "नमस्ते, आप कैसे हैं?", "how are you": "आप कैसे हैं?",
                "i am fine": "मैं ठीक हूँ।", "i'm fine": "मैं ठीक हूँ।", "thank you": "धन्यवाद।",
                "thanks": "शुक्रिया।", "good morning": "सुप्रभात।", "good afternoon": "शुभ दोपहर।",
                "good evening": "शुभ संध्या।", "good night": "शुभ रात्रि।",
                "what is your name": "आपका नाम क्या है?", "my name is": "मेरा नाम है।",
                "where are you": "आप कहाँ हैं?", "why are you late": "आपको देर क्यों हुई?",
                "i love you": "मैं तुमसे प्यार करता हूँ।", "please help me": "कृपया मेरी मदद करें।",
                "help me": "मेरी मदद करें।", "sorry": "माफ़ कीजिए।", "yes": "हाँ।",
                "no": "नहीं।", "welcome": "आपका स्वागत है।", "goodbye": "अलविदा।",
                "i need water": "मुझे पानी चाहिए।", "i am happy": "मैं खुश हूँ।",
                "i am sad": "मैं दुखी हूँ।", "see you later": "फिर मिलते हैं।",
                "i don't understand": "मुझे समझ नहीं आता।", "where is the bathroom": "बाथरूम कहाँ है?",
                "what time is it": "कितने बजे हैं?", "how much is this": "यह कितने का है?",
            },
        }

    @staticmethod
    def _normalize(text: str) -> str:
        text = str(text or "").replace("’", "'").casefold().strip()
        text = re.sub(r"[^\w\s']", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _provider_timeout() -> float:
        try:
            timeout = float(os.environ.get("TRANSLATION_PROVIDER_TIMEOUT_SECONDS", "3"))
        except (TypeError, ValueError):
            timeout = 3.0
        return max(0.5, min(timeout, 10.0))

    @staticmethod
    def _clean_translation(value) -> str:
        return html.unescape(str(value or "")).strip()

    def _translate_libretranslate(self, text: str, target_code: str) -> str:
        """Use a configured LibreTranslate server (ideally self-hosted)."""
        base_url = os.environ.get("LIBRETRANSLATE_URL", "").strip().rstrip("/")
        if not base_url:
            raise RuntimeError("LibreTranslate is not configured")

        endpoint = base_url if base_url.endswith("/translate") else f"{base_url}/translate"
        payload = {
            "q": text,
            "source": "en",
            "target": "zh" if target_code == "zh-CN" else target_code,
            "format": "text",
        }
        api_key = os.environ.get("LIBRETRANSLATE_API_KEY", "").strip()
        if api_key:
            payload["api_key"] = api_key

        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self._provider_timeout()) as response:
            data = json.loads(response.read().decode("utf-8"))
        translated = self._clean_translation(data.get("translatedText"))
        if not translated:
            raise RuntimeError("LibreTranslate returned no translated text")
        return translated

    def _translate_mymemory(self, text: str, target_code: str) -> str:
        """Call MyMemory as the automatic alternative to Google's rate-limited API."""
        query = urlencode({"q": text, "langpair": f"en|{target_code}"})
        request = Request(
            f"https://api.mymemory.translated.net/get?{query}",
            headers={"Accept": "application/json", "User-Agent": "GestureForge-Translation/1.0"},
        )
        with urlopen(request, timeout=self._provider_timeout()) as response:
            data = json.loads(response.read().decode("utf-8"))

        status = data.get("responseStatus")
        if status not in (None, 200, "200", 202, "202"):
            details = data.get("responseDetails") or f"MyMemory response status {status}"
            raise RuntimeError(str(details))

        response_data = data.get("responseData") or {}
        translated = self._clean_translation(response_data.get("translatedText"))
        if not translated:
            raise RuntimeError("MyMemory returned no translated text")
        return translated

    @staticmethod
    def _translate_google(text: str, target_code: str) -> str:
        if not HAS_GOOGLE or GoogleTranslator is None:
            raise RuntimeError("Google Translate fallback is not installed")
        return GoogleTranslator(source="en", target=target_code).translate(text)

    def _remember(self, cache_key: Tuple[str, str], translated: str) -> None:
        with self.cache_lock:
            if len(self.cache) >= 512:
                self.cache.pop(next(iter(self.cache)))
            self.cache[cache_key] = translated

    def translate_text(self, text: str, target_lang: str) -> Tuple[bool, str, str]:
        text = str(text or "").strip()
        if not text:
            return True, "", ""

        # Inappropriate content is refused before any provider is contacted.
        # The blocklist message is returned so callers can hide the text.
        if content_safety_service.contains_bad_content(text):
            return False, "", CONTENT_BLOCKED_MESSAGE

        target_code = self.lang_codes.get(str(target_lang).lower().strip())
        if not target_code:
            return False, "", f"Unsupported target language: {target_lang}"
        if target_code == "en":
            return True, text, "identity"

        normalized = self._normalize(text)
        cache_key = (text.casefold(), target_code)
        with self.cache_lock:
            cached = self.cache.get(cache_key)
        if cached:
            return True, cached, "cache"

        # Exact offline translations take precedence over external services.
        phrase = self.phrases.get(target_code, {}).get(normalized)
        if phrase:
            self._remember(cache_key, phrase)
            return True, phrase, "offline phrasebook"

        # A self-hosted instance avoids public-service quotas. MyMemory is the
        # default alternative; the legacy Google provider is kept as a last
        # resort for phrases the other services cannot translate.
        providers = []
        if os.environ.get("LIBRETRANSLATE_URL", "").strip():
            providers.append(("LibreTranslate", self._translate_libretranslate))
        providers.append(("MyMemory", self._translate_mymemory))
        if HAS_GOOGLE:
            providers.append(("Google Translate", self._translate_google))

        for provider_name, provider in providers:
            try:
                translated = self._clean_translation(provider(text, target_code))
                if translated:
                    # A provider response is still user-visible text: never
                    # return inappropriate content, even from an external API.
                    if content_safety_service.contains_bad_content(translated):
                        logger.warning(
                            "%s translation contained filtered content; hidden",
                            provider_name,
                        )
                        continue
                    self._remember(cache_key, translated)
                    return True, translated, provider_name
            except Exception as exc:
                # Do not put the user's sentence or provider response in logs.
                logger.warning("%s translation failed (%s)", provider_name, type(exc).__name__)

        return (
            False,
            "",
            "Translation providers are temporarily rate-limited or unavailable. "
            "Try again; common phrases can still be translated offline.",
        )


translation_service = TranslationService()
