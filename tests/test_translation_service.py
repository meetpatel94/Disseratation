import json
import re
import unittest
from unittest.mock import patch

from services.phrase_corpus import PHRASE_CORPUS
from services.translation_service import TranslationService


class TranslationServiceTest(unittest.TestCase):
    def setUp(self):
        self.service = TranslationService()
        self.service.cache.clear()
        self.service.reset_cooldowns()

    @patch('services.translation_service.HAS_GOOGLE', False)
    def test_english_and_common_gujarati_and_hindi_work_offline(self):
        self.assertEqual(self.service.translate_text('Hello', 'English')[:2], (True, 'Hello'))
        self.assertEqual(self.service.translate_text('HELLO!', 'Gujarati'), (True, 'નમસ્તે', 'offline phrasebook'))
        self.assertEqual(self.service.translate_text('why are you late?', 'Gujarati'), (True, 'તમે કેમ મોડા છો?', 'offline phrasebook'))
        self.assertEqual(self.service.translate_text('why are you late?', 'Hindi'), (True, 'आपको देर क्यों हुई?', 'offline phrasebook'))
        # Curly apostrophe normalization
        self.assertEqual(self.service.translate_text('I\u2019m fine.', 'Gujarati'), (True, 'હું મજામાં છું.', 'offline phrasebook'))

    @patch('services.translation_service.HAS_GOOGLE', False)
    def test_all_phrase_corpus_sentences_work_offline_in_gujarati_and_hindi(self):
        for sentence in PHRASE_CORPUS:
            ok_gu, text_gu, source_gu = self.service.translate_text(sentence, 'Gujarati')
            self.assertTrue(ok_gu, f'Missing Gujarati offline translation for: {sentence}')
            self.assertTrue(re.search(r'[\u0a80-\u0aff]', text_gu), f'Non-Gujarati text for {sentence}: {text_gu}')
            self.assertEqual(source_gu, 'offline phrasebook')

            ok_hi, text_hi, source_hi = self.service.translate_text(sentence, 'Hindi')
            self.assertTrue(ok_hi, f'Missing Hindi offline translation for: {sentence}')
            self.assertTrue(re.search(r'[\u0900-\u097f]', text_hi), f'Non-Hindi text for {sentence}: {text_hi}')
            self.assertEqual(source_hi, 'offline phrasebook')

    def test_google_gtx_parses_multi_segment_json_and_caches_exact_input(self):
        payloads = [
            (200, json.dumps([[['Paris', 'Paris', None, None, 1]], None, 'en'])),
            (200, json.dumps([[['Paris ', 'Paris '], ['!', '!', None, None, 1]], None, 'en'])),
        ]
        with patch.object(self.service, '_http_get', side_effect=payloads) as mock_get:
            self.assertEqual(self.service.translate_text('Paris', 'French'), (True, 'Paris', 'google_gtx'))
            self.assertEqual(self.service.translate_text('Paris', 'French'), (True, 'Paris', 'cache'))
            self.assertEqual(self.service.translate_text('Paris!', 'French'), (True, 'Paris !', 'google_gtx'))
            self.assertEqual(mock_get.call_count, 2)

    def test_falls_back_to_mymemory_when_google_gtx_fails(self):
        def fake_get(url, params):
            if 'translate.googleapis.com' in url:
                return 429, 'Too Many Requests'
            self.assertIn('mymemory.translated.net', url)
            self.assertEqual(params['langpair'], 'en|gu-IN')
            return 200, json.dumps({
                'responseStatus': 200,
                'responseData': {'translatedText': 'આજે હવામાન &quot;સારું&quot; છે.'},
            })

        with patch.object(self.service, '_http_get', side_effect=fake_get) as mock_get:
            ok, translated, source = self.service.translate_text('The weather is nice today.', 'Gujarati')
            self.assertEqual((ok, translated, source), (True, 'આજે હવામાન "સારું" છે.', 'mymemory'))
            self.assertEqual(mock_get.call_count, 2)

            # Second uncached query should skip rate-limited google_gtx and hit MyMemory directly.
            ok2, _, source2 = self.service.translate_text('Tomorrow is a holiday.', 'Gujarati')
            self.assertTrue(ok2)
            self.assertEqual(source2, 'mymemory')
            self.assertEqual(mock_get.call_count, 3)

    def test_mymemory_rejects_quota_warning_and_falls_back_to_deep_translator(self):
        def fake_get(url, params):
            if 'translate.googleapis.com' in url:
                return 200, '<html>CAPTCHA sorry</html>'
            return 200, json.dumps({
                'responseStatus': 200,
                'responseData': {'translatedText': 'MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY.'},
            })

        with (
            patch.object(self.service, '_http_get', side_effect=fake_get),
            patch('services.translation_service.HAS_GOOGLE', True),
            patch('services.translation_service.GoogleTranslator') as provider,
        ):
            provider.return_value.translate.return_value = 'કસ્ટમ વાક્ય'
            result = self.service.translate_text('Custom sentence here', 'Gujarati')
            self.assertEqual(result, (True, 'કસ્ટમ વાક્ય', 'google'))
            provider.assert_called_once_with(source='en', target='gu')

    def test_transient_timeout_does_not_block_immediate_retry(self):
        with (
            patch.object(self.service, '_http_get', side_effect=TimeoutError('timed out')),
            patch('services.translation_service.HAS_GOOGLE', True),
            patch('services.translation_service.GoogleTranslator') as provider,
        ):
            provider.return_value.translate.side_effect = [TimeoutError(), 'Bonjour']
            self.assertFalse(self.service.translate_text('Unique phrase', 'French')[0])
            self.assertEqual(self.service.translate_text('Unique phrase', 'French'), (True, 'Bonjour', 'google'))

    @patch('services.translation_service.HAS_GOOGLE', True)
    @patch('services.translation_service.GoogleTranslator')
    def test_online_accepts_unchanged_names_via_deep_translator_fallback(self, provider):
        provider.return_value.translate.side_effect = ['Paris', 'Paris!']
        with patch.object(self.service, '_http_get', side_effect=ConnectionError('down')):
            for text in ('Paris', 'Paris', 'Paris!'):
                self.assertEqual(self.service.translate_text(text, 'French')[:2], (True, text))
            self.assertEqual(provider.return_value.translate.call_count, 2)

    def test_all_providers_rate_limited_returns_clear_message(self):
        with (
            patch.object(self.service, '_http_get', return_value=(429, 'rate limited')),
            patch('services.translation_service.HAS_GOOGLE', False),
        ):
            ok, translated, error = self.service.translate_text('Unseen phrase xyz', 'Gujarati')
            self.assertFalse(ok)
            self.assertEqual(translated, '')
            self.assertIn('rate-limited', error)


if __name__ == '__main__':
    unittest.main()
