import unittest
from unittest.mock import patch

from services.translation_service import TranslationService


class TranslationServiceTest(unittest.TestCase):
    def setUp(self):
        self.service = TranslationService()
        self.service.cache.clear()

    @patch('services.translation_service.HAS_GOOGLE', False)
    def test_english_and_common_gujarati_work_offline(self):
        self.assertEqual(self.service.translate_text('Hello', 'English')[:2], (True, 'Hello'))
        self.assertEqual(self.service.translate_text('HELLO!', 'Gujarati')[:2], (True, 'નમસ્તે'))

    @patch('services.translation_service.HAS_GOOGLE', True)
    @patch('services.translation_service.GoogleTranslator')
    def test_online_accepts_unchanged_names_and_caches_exact_input(self, provider):
        provider.return_value.translate.side_effect = ['Paris', 'Paris!']
        for text in ('Paris', 'Paris', 'Paris!'):
            self.assertEqual(self.service.translate_text(text, 'French')[:2], (True, text))
        self.assertEqual(provider.return_value.translate.call_count, 2)

    @patch('services.translation_service.HAS_GOOGLE', True)
    @patch('services.translation_service.GoogleTranslator')
    def test_online_failure_can_be_retried(self, provider):
        provider.return_value.translate.side_effect = [TimeoutError(), 'Bonjour']
        self.assertFalse(self.service.translate_text('Hello', 'French')[0])
        self.assertEqual(self.service.translate_text('Hello', 'French')[:2], (True, 'Bonjour'))
