import json
import unittest
from unittest.mock import MagicMock, patch

from services.translation_service import TranslationService


class TranslationServiceTest(unittest.TestCase):
    def setUp(self):
        self.service = TranslationService()
        self.service.cache.clear()

    @patch('services.translation_service.HAS_GOOGLE', False)
    def test_english_and_common_gujarati_work_offline(self):
        self.assertEqual(self.service.translate_text('Hello', 'English')[:2], (True, 'Hello'))
        self.assertEqual(self.service.translate_text('HELLO!', 'Gujarati')[:2], (True, 'નમસ્તે'))
        self.assertEqual(
            self.service.translate_text('why are you late?', 'Gujarati')[:2],
            (True, 'તમને મોડું કેમ થયું?'),
        )

    @patch.object(TranslationService, '_translate_mymemory', return_value='તમે ક્યાં છો?')
    @patch.object(TranslationService, '_translate_google')
    def test_unknown_sentence_uses_mymemory_and_caches(self, google, mymemory):
        first = self.service.translate_text('Where are we meeting?', 'Gujarati')
        second = self.service.translate_text('Where are we meeting?', 'Gujarati')

        self.assertEqual(first, (True, 'તમે ક્યાં છો?', 'MyMemory'))
        self.assertEqual(second, (True, 'તમે ક્યાં છો?', 'cache'))
        mymemory.assert_called_once_with('Where are we meeting?', 'gu')
        google.assert_not_called()

    @patch('services.translation_service.HAS_GOOGLE', True)
    @patch.object(TranslationService, '_translate_mymemory', side_effect=TimeoutError())
    @patch.object(TranslationService, '_translate_google', return_value='Bonjour')
    def test_google_is_used_only_after_alternative_provider_fails(self, google, mymemory):
        result = self.service.translate_text('Good afternoon', 'French')

        self.assertEqual(result, (True, 'Bonjour', 'Google Translate'))
        mymemory.assert_called_once_with('Good afternoon', 'fr')
        google.assert_called_once_with('Good afternoon', 'fr')

    @patch.dict('os.environ', {'LIBRETRANSLATE_URL': 'http://localhost:5001'})
    @patch.object(TranslationService, '_translate_libretranslate', return_value='Hola')
    @patch.object(TranslationService, '_translate_mymemory')
    def test_configured_libretranslate_is_preferred(self, mymemory, libretranslate):
        result = self.service.translate_text('Good morning', 'Spanish')

        self.assertEqual(result, (True, 'Hola', 'LibreTranslate'))
        libretranslate.assert_called_once_with('Good morning', 'es')
        mymemory.assert_not_called()

    def test_mymemory_request_encodes_text_and_reads_translation(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            'responseStatus': 200,
            'responseData': {'translatedText': 'Vous êtes en retard ?'},
        }).encode('utf-8')

        with patch('services.translation_service.urlopen', return_value=response) as open_url:
            translated = self.service._translate_mymemory('Why are you late?', 'fr')

        self.assertEqual(translated, 'Vous êtes en retard ?')
        request = open_url.call_args.args[0]
        self.assertIn('q=Why+are+you+late%3F', request.full_url)
        self.assertIn('langpair=en%7Cfr', request.full_url)
        self.assertGreater(open_url.call_args.kwargs['timeout'], 0)

    @patch('services.translation_service.HAS_GOOGLE', True)
    @patch.object(TranslationService, '_translate_mymemory', side_effect=TimeoutError())
    @patch.object(TranslationService, '_translate_google', side_effect=[TimeoutError(), 'Bonjour'])
    def test_provider_failure_does_not_poison_cache_and_can_be_retried(self, google, mymemory):
        first = self.service.translate_text('Hello there', 'French')
        second = self.service.translate_text('Hello there', 'French')

        self.assertFalse(first[0])
        self.assertEqual(second[:2], (True, 'Bonjour'))
        self.assertEqual(google.call_count, 2)
        self.assertEqual(mymemory.call_count, 2)

    def test_unsupported_language_reports_a_clear_error(self):
        ok, translated, error = self.service.translate_text('Hello', 'Klingon')

        self.assertFalse(ok)
        self.assertEqual(translated, '')
        self.assertIn('Unsupported target language', error)


if __name__ == '__main__':
    unittest.main()
