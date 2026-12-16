"""GestureForge translation service.

Offline phrasebook handles common sign-language phrases immediately (including
Gujarati) without external requests. Unknown sentences fall back to Google
Translate with caching and a strict request cooldown.
"""
import re
import threading
import time
from typing import Dict, Tuple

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
        self.cache: Dict[str, str] = {}
        self.cache_lock = threading.Lock()
        self.request_lock = threading.Lock()
        self.last_request_at = 0.0
        self.minimum_request_interval = 8.0
        self.lang_codes = {
            "english": "en", "en": "en", "hindi": "hi", "hi": "hi",
            "gujarati": "gu", "gu": "gu", "marathi": "mr", "mr": "mr",
            "bengali": "bn", "bn": "bn", "tamil": "ta", "ta": "ta",
            "telugu": "te", "te": "te", "punjabi": "pa", "pa": "pa",
            "spanish": "es", "es": "es", "french": "fr", "fr": "fr",
            "german": "de", "de": "de", "arabic": "ar", "ar": "ar",
            "japanese": "ja", "ja": "ja", "chinese": "zh-CN", "zh-cn": "zh-CN",
        }
        # Exact phrase translations for common sign-language studio tests/use.
        self.phrases = {
            "gu": {
                "hi": "હાય", "hello": "નમસ્તે", "hi how are you": "હાય, તમે કેમ છો?",
                "hello how are you": "નમસ્તે, તમે કેમ છો?", "how are you": "તમે કેમ છો?",
                "i am fine": "હું મજામાં છું.", "i'm fine": "હું મજામાં છું.",
                "thank you": "આભાર.", "thanks": "આભાર.", "good morning": "સુપ્રભાત.",
                "good afternoon": "શુભ બપોર.", "good evening": "શુભ સાંજ.",
                "good night": "શુભ રાત્રિ.", "what is your name": "તમારું નામ શું છે?",
                "my name is": "મારું નામ છે.", "where are you": "તમે ક્યાં છો?",
                "i love you": "હું તને પ્રેમ કરું છું.", "please help me": "કૃપા કરીને મને મદદ કરો.",
                "help me": "મને મદદ કરો.", "sorry": "માફ કરશો.", "yes": "હા.",
                "no": "ના.", "welcome": "આવકાર છે.", "goodbye": "આવજો.",
                "i need water": "મને પાણી જોઈએ છે.", "i am happy": "હું ખુશ છું.",
                "i am sad": "હું દુઃખી છું.", "see you later": "ફરી મળીશું.",
            },
            "hi": {
                "hi": "नमस्ते", "hello": "नमस्ते", "hi how are you": "नमस्ते, आप कैसे हैं?",
                "hello how are you": "नमस्ते, आप कैसे हैं?", "how are you": "आप कैसे हैं?",
                "i am fine": "मैं ठीक हूँ।", "i'm fine": "मैं ठीक हूँ।", "thank you": "धन्यवाद।",
                "thanks": "शुक्रिया।", "good morning": "सुप्रभात।", "good afternoon": "शुभ दोपहर।",
                "good evening": "शुभ संध्या।", "good night": "शुभ रात्रि।",
                "what is your name": "आपका नाम क्या है?", "my name is": "मेरा नाम है।",
                "where are you": "आप कहाँ हैं?", "i love you": "मैं तुमसे प्यार करता हूँ।",
                "please help me": "कृपया मेरी मदद करें।", "help me": "मेरी मदद करें।",
                "sorry": "माफ़ कीजिए।", "yes": "हाँ।", "no": "नहीं।", "welcome": "आपका स्वागत है।",
                "goodbye": "अलविदा।", "i need water": "मुझे पानी चाहिए।", "i am happy": "मैं खुश हूँ।",
                "i am sad": "मैं दुखी हूँ।", "see you later": "फिर मिलते हैं।",
            },
        }

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.casefold().strip()
        text = re.sub(r"[^\w\s']", " ", text)
        return re.sub(r"\s+", " ", text).strip()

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
        cache_key = f"{normalized}::{target_code}"
        with self.cache_lock:
            cached = self.cache.get(cache_key)
        if cached:
            return True, cached, ""

        # Offline exact-phrase match: no network, no API quota, instant response.
        phrase = self.phrases.get(target_code, {}).get(normalized)
        if phrase:
            with self.cache_lock:
                self.cache[cache_key] = phrase
            return True, phrase, "offline phrasebook"

        if not HAS_GOOGLE:
            return False, "", "Phrase not in offline dictionary. Install dependency: python -m pip install deep-translator"

        # Unknown phrases use one serialized Google request with a long cooldown.
        with self.request_lock:
            elapsed = time.monotonic() - self.last_request_at
            wait_for = self.minimum_request_interval - elapsed
            if wait_for > 0:
                time.sleep(wait_for)
            self.last_request_at = time.monotonic()
            try:
                translated = GoogleTranslator(source="auto", target=target_code).translate(text)
                translated = str(translated or "").strip()
                if translated and self._normalize(translated) != normalized:
                    with self.cache_lock:
                        self.cache[cache_key] = translated
                    return True, translated, "google"
                return False, "", "Online provider returned empty or unchanged text. Try again later."
            except Exception as exc:
                short_error = str(exc).splitlines()[0][:220]
                logger.warning("Online translation failed (%s): %s", target_code, short_error)
                return False, "", "Online translation is temporarily rate-limited or unavailable. Common phrases still work offline."


translation_service = TranslationService()
