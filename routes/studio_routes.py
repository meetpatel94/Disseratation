from flask import Blueprint, render_template, jsonify, request
from core.recognition.recognition_state import recognition_state
from services.sentence_completion_service import sentence_completion_service
from services.translation_service import translation_service
from services.word_suggestion_service import word_suggestion_service
from services.state_service import global_state

studio_bp = Blueprint("studio", __name__)

@studio_bp.route("/sign-language-studio")
def sign_language_studio():
    global_state.update_state({"active_module": "studio"})
    return render_template("studio/index.html")

@studio_bp.route("/api/studio/status", methods=["GET"])
def get_studio_status():
    return jsonify(recognition_state.get_snapshot())

@studio_bp.route("/api/studio/suggestions", methods=["GET"])
def get_word_suggestions():
    prefix = request.args.get("prefix", "").strip()
    suggestions = word_suggestion_service.get_suggestions(prefix, max_results=5)
    return jsonify({"success": True, "prefix": prefix, "suggestions": suggestions})

@studio_bp.route("/api/studio/completions", methods=["GET"])
def get_sentence_completions():
    text = request.args.get("text", "")
    caret = request.args.get("caret", default=None, type=int)
    limit = request.args.get("limit", default=3, type=int)
    user_id = (request.args.get("user_id", "") or "").strip()
    return jsonify(sentence_completion_service.complete(text, caret=caret, limit=limit, user_id=user_id or None))

@studio_bp.route("/api/studio/completions/accept", methods=["POST"])
def accept_sentence_completion():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    accepted = data.get("suggestion", "") or data.get("text_accepted", "")
    caret = data.get("caret", None)
    try:
        caret = int(caret) if caret is not None else None
    except (TypeError, ValueError):
        caret = None
    user_id = str(data.get("user_id", "") or "").strip()
    remembered = sentence_completion_service.register_acceptance(text=text, accepted=accepted, caret=caret, user_id=user_id or None)
    return jsonify({"success": True, "remembered": bool(remembered)})

@studio_bp.route("/api/studio/translate", methods=["POST"])
def translate():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "") or "").strip()
    target_lang = str(data.get("target_lang", "English") or "English")
    if not text:
        return jsonify({"success": True, "translated_text": "", "target_lang": target_lang})

    ok, translated, info = translation_service.translate_text(text, target_lang)
    payload = {
        "success": ok,
        "original_text": text,
        "translated_text": translated if ok else "",
        "target_lang": target_lang,
    }
    if not ok:
        payload["error"] = info
        return jsonify(payload), 502
    if info:
        payload["source"] = info
    return jsonify(payload)

@studio_bp.route("/api/studio/sentence/action", methods=["POST"])
def manage_sentence():
    data = request.get_json(silent=True) or {}
    action = data.get("action")
    text = data.get("text", "")
    if action == "clear":
        recognition_state.clear_sentence()
    elif action == "backspace":
        recognition_state.backspace_sentence()
    elif action == "set":
        recognition_state.set_sentence(text)
    return jsonify({"success": True, "sentence": recognition_state.get_snapshot()["sentence"]})
