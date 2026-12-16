"""Tests for the content safety filter (bad words / abusive sentences).

Covers:
  * the standalone service (matching, masking, obfuscations, false positives)
  * recognition state write paths (typed + committed letters)
  * studio API routes (translate / sentence action / suggestions / completions)
  * translation service refusal
  * connect room text + display name rejection
  * custom gesture name/description rejection
  * profile/custom-gesture naming safety
"""

import json
import unittest
from unittest.mock import patch

from services.content_safety_service import (
    CONTENT_BLOCKED_MESSAGE,
    FILTERED_PLACEHOLDER_MESSAGE,
    ContentAnalysis,
    content_safety_service,
)

try:
    from flask import Flask

    HAS_FLASK = True
except ImportError:  # pragma: no cover
    HAS_FLASK = False


class ContentSafetyServiceTest(unittest.TestCase):
    def test_bad_words_are_blocked_and_masked(self):
        cases = ["fuck", "fuck you", "You are an idiot", "sh1t", "f*ck", "f.u.c.k",
                 "f u c k", "fuuuck", "bitches", "b!tch", "asshole", "bullshit",
                 "bhosdike", "b h o s d i k e", "chutiya", "gandu", "madarchod",
                 "मादरचोद", "भोसड़ीके", "ભોસડીકે", "wtf", "c0ck", "p0rn", "a$$hole"]
        for text in cases:
            analysis = content_safety_service.analyze(text)
            self.assertTrue(analysis.blocked, text)
            self.assertIn("*", analysis.masked_text, text)
            # The original word must not survive inside the masked text.
            for match in analysis.matches:
                self.assertNotIn(match, analysis.masked_text.lower())

    def test_bad_sentences_are_blocked(self):
        for text in ["kill yourself", "i hate you", "shut up", "you are stupid",
                     "you are so ugly", "i will kill you", "teri maa ki chut",
                     "gand mara", "chup kar", "tujhe maar dunga", "go die"]:
            self.assertTrue(content_safety_service.contains_bad_content(text), text)

    def test_normal_sentences_and_words_are_allowed(self):
        for text in ["Hello", "Hello, how are you?", "I am fine", "class",
                     "assess", "shell", "cocktail", "assassin", "Where is the bathroom?",
                     "I need help", "pass", "grass", "glass", "mass", "assume",
                     "asset", "document", "success", "hello world", "good morning",
                     "I am going home", "Why are you late?", "I'm fine", "kiss",
                     "helmet", "spicy food", "I love you", "thank you", "welcome",
                     "shift", "shirt", "sheet", "Hii", "Peace", "Okay", "Stop"]:
            analysis = content_safety_service.analyze(text)
            self.assertFalse(analysis.blocked, text)
            self.assertEqual(analysis.masked_text, text)

    def test_masking_keeps_sentence_shape(self):
        analysis = content_safety_service.analyze("Hello you are an idiot")
        self.assertTrue(analysis.blocked)
        self.assertTrue(analysis.masked_text.startswith("Hello *** *** ** "))
        self.assertEqual(len(analysis.masked_text), len("Hello you are an idiot"))

    def test_mask_text_returns_clean_text_unchanged(self):
        self.assertEqual(content_safety_service.mask_text("Good morning"), "Good morning")

    def test_existing_masked_placeholder_is_treated_as_filtered(self):
        self.assertTrue(content_safety_service.contains_bad_content("Hello *****"))


class RecognitionStateSafetyTest(unittest.TestCase):
    def setUp(self):
        from core.recognition.recognition_state import recognition_state

        self.state = recognition_state
        self.state.clear_sentence()

    def tearDown(self):
        self.state.clear_sentence()

    def test_set_sentence_masks_bad_content(self):
        self.state.set_sentence("Hello you are an idiot")
        snapshot = self.state.get_snapshot()
        self.assertTrue(snapshot["sentence_filtered"])
        self.assertNotIn("idiot", snapshot["sentence"].lower())
        self.assertIn("*", snapshot["sentence"])

    def test_clean_sentence_is_untouched(self):
        self.state.set_sentence("Hello how are you?")
        snapshot = self.state.get_snapshot()
        self.assertFalse(snapshot["sentence_filtered"])
        self.assertEqual(snapshot["sentence"], "Hello how are you?")

    def test_backspace_and_clear_reset_filter_flag(self):
        self.state.set_sentence("fuck")
        self.state.backspace_sentence()
        self.state.clear_sentence()
        snapshot = self.state.get_snapshot()
        self.assertEqual(snapshot["sentence"], "")
        self.assertFalse(snapshot["sentence_filtered"])


class TranslationServiceSafetyTest(unittest.TestCase):
    def test_translate_refuses_bad_text_without_calling_providers(self):
        from services.translation_service import TranslationService

        service = TranslationService()
        with patch.object(TranslationService, "_translate_mymemory") as mymemory, \
                patch.object(TranslationService, "_translate_google") as google:
            ok, translated, reason = service.translate_text("you are an idiot", "Hindi")
        self.assertFalse(ok)
        self.assertEqual(translated, "")
        self.assertEqual(reason, CONTENT_BLOCKED_MESSAGE)
        mymemory.assert_not_called()
        google.assert_not_called()

    def test_translate_masks_bad_provider_output(self):
        from services.translation_service import TranslationService

        service = TranslationService()
        service.cache.clear()
        with patch.object(TranslationService, "_translate_mymemory", return_value="fuck you"):
            ok, translated, provider = service.translate_text("The weather is nice", "Hindi")
        self.assertFalse(ok)

    def test_clean_text_still_translates(self):
        from services.translation_service import TranslationService

        service = TranslationService()
        ok, translated, provider = service.translate_text("hello", "Gujarati")
        self.assertTrue(ok)
        self.assertEqual(translated, "નમસ્તે")


@unittest.skipUnless(HAS_FLASK, "Flask is not installed")
class StudioRouteSafetyTest(unittest.TestCase):
    def setUp(self):
        from routes.studio_routes import studio_bp

        self.app = Flask(__name__)
        self.app.register_blueprint(studio_bp)
        self.client = self.app.test_client()

    def test_translate_route_blocks_bad_text(self):
        with patch("routes.studio_routes.translation_service.translate_text") as translate:
            response = self.client.post(
                "/api/studio/translate",
                data=json.dumps({"text": "fuck you", "target_lang": "Hindi"}),
                content_type="application/json",
            )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["blocked"])
        self.assertFalse(payload["success"])
        self.assertEqual(payload["translated_text"], "")
        self.assertEqual(payload["error"], CONTENT_BLOCKED_MESSAGE)
        translate.assert_not_called()

    def test_translate_route_returns_masked_original_for_bad_text(self):
        response = self.client.post(
            "/api/studio/translate",
            data=json.dumps({"text": "Hello idiot", "target_lang": "Hindi"}),
            content_type="application/json",
        )
        payload = response.get_json()
        self.assertNotIn("idiot", payload["original_text"].lower())
        self.assertIn("*", payload["original_text"])

    def test_translate_route_blocks_bad_translated_output(self):
        with patch(
            "routes.studio_routes.translation_service.translate_text",
            return_value=(True, "तुम बेवकूफ हो fuck", "MyMemory"),
        ):
            response = self.client.post(
                "/api/studio/translate",
                data=json.dumps({"text": "Hello", "target_lang": "Hindi"}),
                content_type="application/json",
            )
        payload = response.get_json()
        self.assertTrue(payload["blocked"])
        self.assertFalse(payload["success"])
        self.assertEqual(payload["translated_text"], "")

    def test_sentence_action_masks_bad_text(self):
        from core.recognition.recognition_state import recognition_state

        recognition_state.clear_sentence()
        response = self.client.post(
            "/api/studio/sentence/action",
            data=json.dumps({"action": "set", "text": "you are an idiot"}),
            content_type="application/json",
        )
        payload = response.get_json()
        self.assertTrue(payload["blocked"])
        self.assertNotIn("idiot", payload["sentence"].lower())
        self.assertIn("*", payload["sentence"])
        recognition_state.clear_sentence()

    def test_suggestions_blocked_for_bad_prefix(self):
        response = self.client.get("/api/studio/suggestions", query_string={"prefix": "fuck"})
        payload = response.get_json()
        self.assertTrue(payload["blocked"])
        self.assertEqual(payload["suggestions"], [])

    def test_completions_blocked_for_bad_text(self):
        response = self.client.get("/api/studio/completions", query_string={"text": "you are an idiot"})
        payload = response.get_json()
        self.assertTrue(payload["blocked"])
        self.assertEqual(payload["suggestions"], [])
        self.assertNotIn("idiot", payload["text"].lower())

    def test_accept_completion_never_remembers_bad_text(self):
        response = self.client.post(
            "/api/studio/completions/accept",
            data=json.dumps({"text": "I need", "suggestion": "I need a fucking break"}),
            content_type="application/json",
        )
        payload = response.get_json()
        self.assertTrue(payload["blocked"])
        self.assertFalse(payload["remembered"])


class ConnectSafetyTest(unittest.TestCase):
    def setUp(self):
        from services.connect_room_service import connect_room_service

        self.service = connect_room_service
        with self.service._lock:
            for room in list(self.service._rooms.values()):
                for participant in room.participants.values():
                    participant.detach()
            self.service._rooms.clear()
            self.service._ws_index.clear()

    def tearDown(self):
        with self.service._lock:
            for room in list(self.service._rooms.values()):
                for participant in room.participants.values():
                    participant.detach()
            self.service._rooms.clear()
            self.service._ws_index.clear()

    def test_inappropriate_display_name_is_rejected(self):
        result = self.service.create_room("you idiot", "pass1234", "device-a")
        self.assertFalse(result["success"])
        self.assertEqual(result["error"], "inappropriate_content")

    def test_clean_display_name_is_accepted(self):
        result = self.service.create_room("Rahul", "pass1234", "device-a")
        self.assertTrue(result["success"], result)

    def test_bad_chat_message_is_rejected_before_relay(self):
        class FakeWs:
            def __init__(self):
                self.sent = []

            def send(self, raw):
                self.sent.append(json.loads(raw))

        ws = FakeWs()
        auth = self.service.create_room("Rahul", "pass1234", "device-a")
        self.service.handle_message(ws, json.dumps({
            "type": "create",
            "code": auth["code"],
            "client_id": auth["participant"]["client_id"],
            "role": auth["participant"]["role"],
            "display_name": auth["participant"]["display_name"],
            "session_token": auth["session_token"],
        }))
        ws.sent.clear()
        self.service.handle_message(ws, json.dumps({"type": "message", "text": "fuck you"}))
        errors = [m for m in ws.sent if m.get("type") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["error"], "inappropriate_content")
        relayed = [m for m in ws.sent if m.get("type") == "text"]
        self.assertEqual(relayed, [])


class CustomGestureSafetyTest(unittest.TestCase):
    def test_bad_gesture_name_is_rejected(self):
        import tempfile

        from core.custom_gestures.service import CustomGestureService

        with tempfile.TemporaryDirectory() as tmp:
            service = CustomGestureService(base_dir=tmp, capture_interval=0.0)
            result = service.start_capture("fuck you", target_samples=3)
            self.assertFalse(result["success"])
            self.assertEqual(result["error"], CONTENT_BLOCKED_MESSAGE)

    def test_bad_gesture_description_is_rejected(self):
        import tempfile

        from core.custom_gestures.service import CustomGestureService

        with tempfile.TemporaryDirectory() as tmp:
            service = CustomGestureService(base_dir=tmp, capture_interval=0.0)
            result = service.start_capture("hello", description="you are an idiot", target_samples=3)
            self.assertFalse(result["success"])
            self.assertEqual(result["error"], CONTENT_BLOCKED_MESSAGE)

    def test_clean_gesture_name_is_accepted(self):
        import tempfile

        from core.custom_gestures.service import CustomGestureService

        with tempfile.TemporaryDirectory() as tmp:
            service = CustomGestureService(base_dir=tmp, capture_interval=0.0)
            result = service.start_capture("hello", description="greeting", target_samples=3)
            self.assertTrue(result["success"], result)


class ProfileSafetyTest(unittest.TestCase):
    def test_profile_display_name_is_masked(self):
        from services.user_profile_service import UserProfileService

        service = UserProfileService()
        profile = service.update_profile("safety-test-user", {"display_name": "you idiot"})
        self.assertNotIn("idiot", profile.display_name.lower())
        self.assertIn("*", profile.display_name)

        clean = service.update_profile("safety-test-user", {"display_name": "Alex"})
        self.assertEqual(clean.display_name, "Alex")


if __name__ == "__main__":
    unittest.main()
