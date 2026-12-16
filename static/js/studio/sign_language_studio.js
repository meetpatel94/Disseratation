/**
 * Sign Language Studio Client Controller
 * Fixed Word Suggestions Click Flow & State Synchronization
 */

class StudioSignManager {
    constructor() {
        this.pollInterval = 120;
        this.isPolling = false;
        this.timeoutId = null;
        this.confidenceThreshold = 70.0;

        // Translation Tracker & Cache
        this.translationCache = new Map();
        this.manualDebounceTimer = null;
        this.translationRequestId = 0;
        // Wait for a word boundary or a longer pause while signing letters;
        // serialize calls and cap public-provider requests per browser.
        this.translationDebounceMs = 650;
        this.translationPartialDebounceMs = 1800;
        this.translationMinIntervalMs = 2500;
        this.lastTranslationRequestAt = 0;
        this.translationInFlight = false;
        this.pendingTranslation = null;
        this.sentenceRevision = 0;
        this.pendingSentenceActions = 0;
        this.sentenceActions = Promise.resolve();

        // Word Suggestion Tracker & Cache
        this.lastSuggestedPrefix = null;
        this.suggestionCache = new Map();

        // DOM Cache
        this.signDisplay = document.getElementById('display-current-sign');
        this.confDisplay = document.getElementById('display-confidence-val');
        this.confBar = document.getElementById('display-confidence-bar') || document.querySelector('.overlay-conf-fill');
        this.statusDisplay = document.getElementById('display-prediction-status') || document.querySelector('.overlay-status-row strong');

        this.sentenceInput = document.getElementById('sentence-input-area');
        this.charCountElem = document.getElementById('char-count');
        this.wordCountElem = document.getElementById('word-count');
        this.suggestionsContainer = document.getElementById('suggestions-container');

        this.targetLangSelect = document.getElementById('select-target-lang');
        this.metaTargetLang = document.getElementById('meta-target-lang');
        this.translatedBox = document.getElementById('translated-output-box');
        this.translationStatus = document.getElementById('translation-status-text');
        this.filterNotice = document.getElementById('content-filter-notice');

        this.init();
    }

    /**
     * Shared browser-side content filter (mirrors the server blocklist).
     * Bad words or abusive sentences must never be displayed.
     */
    contentFilter() {
        return window.GestureForgeContentFilter || null;
    }

    filterText(text) {
        const raw = String(text || '');
        const filter = this.contentFilter();
        if (!filter) {
            return { blocked: false, maskedText: raw, matches: [] };
        }
        try {
            const analysis = filter.analyze(raw);
            return {
                blocked: !!analysis.blocked,
                maskedText: typeof analysis.maskedText === 'string' ? analysis.maskedText : raw,
                matches: analysis.matches || []
            };
        } catch (err) {
            return { blocked: false, maskedText: raw, matches: [] };
        }
    }

    filteredMessage() {
        const filter = this.contentFilter();
        if (filter && filter.messages && filter.messages.filtered) {
            return filter.messages.filtered;
        }
        return 'This sentence contains filtered language and is not displayed.';
    }

    showFilterNotice(message) {
        if (!this.filterNotice) return;
        this.filterNotice.textContent = message || this.filteredMessage();
        this.filterNotice.hidden = false;
    }

    hideFilterNotice() {
        if (!this.filterNotice) return;
        this.filterNotice.hidden = true;
        this.filterNotice.textContent = '';
    }

    /**
     * Replace the sentence box content with the masked copy of flagged text.
     * Masking preserves length, so the caret position stays valid.
     */
    applyMaskedSentence(maskedText) {
        if (!this.sentenceInput) return maskedText;
        const caret = this.sentenceInput.selectionStart;
        this.sentenceInput.value = maskedText;
        if (caret != null) {
            try { this.sentenceInput.setSelectionRange(caret, caret); } catch (err) {}
        }
        this.showFilterNotice();
        return maskedText;
    }

    renderFilteredOutput() {
        const message = this.filteredMessage();
        if (this.translatedBox) {
            this.translatedBox.textContent = message;
            this.translatedBox.classList.add('is-filtered');
        }
        if (this.translationStatus) {
            this.translationStatus.innerText = 'FILTERED · HIDDEN';
            this.translationStatus.className = 'text-accent-danger';
        }
    }

    clearFilteredOutput() {
        if (this.translatedBox) this.translatedBox.classList.remove('is-filtered');
    }

    init() {
        this.bindEvents();
        this.startPolling();
        this.updateSuggestions("");
        window.addEventListener('beforeunload', () => this.stopPolling());
    }

    bindEvents() {
        const btnClear = document.getElementById('btn-clear-sentence');
        const btnBackspace = document.getElementById('btn-backspace-sentence');
        const qaClear = document.getElementById('qa-clear');
        const qaCopy = document.getElementById('qa-copy');

        if (btnClear) btnClear.addEventListener('click', () => this.clearSentence());
        if (qaClear) qaClear.addEventListener('click', () => this.clearSentence());
        if (btnBackspace) btnBackspace.addEventListener('click', () => this.postSentenceAction('backspace'));

        // Language Dropdown Auto-Trigger
        if (this.targetLangSelect) {
            this.targetLangSelect.addEventListener('change', (e) => {
                const newLang = e.target.value;
                if (this.metaTargetLang) this.metaTargetLang.innerText = newLang;
                this.onSentenceChanged(this.sentenceInput ? this.sentenceInput.value : "", true);
            });
        }

        // Manual Keystroke Debouncing
        if (this.sentenceInput) {
            this.sentenceInput.addEventListener('input', () => {
                let text = this.sentenceInput.value;
                const analysis = this.filterText(text);
                if (analysis.blocked) {
                    // Mask the bad word/sentence immediately so it is never
                    // visible in the sentence box.
                    text = this.applyMaskedSentence(analysis.maskedText);
                } else {
                    this.hideFilterNotice();
                }
                this.updateCounts();
                this.onSentenceChanged(text);
                this.postSentenceAction('set', text);
            });
        }

        if (qaCopy) {
            qaCopy.addEventListener('click', () => {
                const text = this.translatedBox ? this.translatedBox.innerText : (this.sentenceInput ? this.sentenceInput.value : '');
                if (text && text !== "Start signing...") {
                    navigator.clipboard.writeText(text).then(() => {
                        alert('Copied to clipboard!');
                    }).catch(() => {
                        alert('Copied: ' + text);
                    });
                }
            });
        }
    }

    clearSentence() {
        this.postSentenceAction('clear');
        if (this.sentenceInput) this.sentenceInput.value = '';
        this.updateCounts();
        this.onSentenceChanged('', true);
    }

    postSentenceAction(action, text = '') {
        const revision = ++this.sentenceRevision;
        this.pendingSentenceActions += 1;
        this.sentenceActions = this.sentenceActions.then(async () => {
            try {
                const res = await fetch('/api/studio/sentence/action', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ action, text })
                });
                if (!res.ok) throw new Error(`HTTP ${res.status}`);
                const data = await res.json();
                if (revision === this.sentenceRevision && this.sentenceInput &&
                    typeof data.sentence === 'string' && this.sentenceInput.value !== data.sentence) {
                    this.sentenceInput.value = data.sentence;
                    this.updateCounts();
                    this.onSentenceChanged(data.sentence);
                }
            } catch (err) {
                console.error('Sentence synchronization failed:', err);
            } finally {
                this.pendingSentenceActions -= 1;
            }
        });
        return this.sentenceActions;
    }

    /**
     * Extracts the active incomplete trailing word (ignoring complete trailing spaces)
     */
    extractCurrentWord(sentence) {
        if (!sentence) return "";
        if (sentence.endsWith(" ")) return "";
        const parts = sentence.trimEnd().split(/\s+/);
        return parts.length > 0 ? parts[parts.length - 1] : "";
    }

    /**
     * Dynamic Word Suggestion Query & DOM Renderer
     */
    async updateSuggestions(sentence) {
        const currentWord = this.extractCurrentWord(sentence);

        if (!currentWord) {
            this.renderSuggestionChips([]);
            this.lastSuggestedPrefix = "";
            return;
        }

        if (currentWord === this.lastSuggestedPrefix) {
            return;
        }
        this.lastSuggestedPrefix = currentWord;

        const cacheKey = currentWord.toUpperCase();
        if (this.suggestionCache.has(cacheKey)) {
            this.renderSuggestionChips(this.suggestionCache.get(cacheKey));
            return;
        }

        try {
            const res = await fetch(`/api/studio/suggestions?prefix=${encodeURIComponent(currentWord)}`);
            if (res.ok) {
                const data = await res.json();
                const suggestions = data.suggestions || [];
                this.suggestionCache.set(cacheKey, suggestions);
                if (currentWord === this.lastSuggestedPrefix) {
                    this.renderSuggestionChips(suggestions);
                }
            }
        } catch (err) {
            this.renderSuggestionChips([]);
        }
    }

    renderSuggestionChips(suggestions) {
        if (!this.suggestionsContainer) return;

        this.suggestionsContainer.innerHTML = '';

        if (!suggestions || suggestions.length === 0) {
            const emptyLabel = document.createElement('span');
            emptyLabel.style.color = 'var(--text-muted)';
            emptyLabel.style.fontSize = '0.78rem';
            emptyLabel.style.padding = '0.3rem 0';
            emptyLabel.innerText = this.lastSuggestedPrefix ? 'No matching words' : 'Type or sign letters...';
            this.suggestionsContainer.appendChild(emptyLabel);
            return;
        }

        suggestions.slice(0, 5).forEach(word => {
            const btn = document.createElement('button');
            btn.className = 'chip-btn-sm';
            btn.innerText = word;
            btn.addEventListener('click', (e) => {
                e.preventDefault();
                this.applySuggestion(word);
            });
            this.suggestionsContainer.appendChild(btn);
        });
    }

    /**
     * Replaces the incomplete trailing word with the selected word and appends a trailing space
     */
    applySuggestion(selectedWord) {
        if (!this.sentenceInput) return;

        let currentText = this.sentenceInput.value;
        let newSentence = "";

        if (currentText.endsWith(" ") || !currentText.trim()) {
            newSentence = currentText.trimEnd() ? `${currentText.trimEnd()} ${selectedWord} ` : `${selectedWord} `;
        } else {
            const lastSpaceIdx = currentText.lastIndexOf(" ");
            if (lastSpaceIdx === -1) {
                newSentence = `${selectedWord} `;
            } else {
                newSentence = `${currentText.substring(0, lastSpaceIdx + 1)}${selectedWord} `;
            }
        }

        // 1. Update DOM textarea immediately
        this.sentenceInput.value = newSentence;

        // 2. Synchronize Backend State immediately to prevent polling overwrite
        this.postSentenceAction('set', newSentence);

        // 3. Update character and word counters immediately
        this.updateCounts();

        // 4. Trigger Real-Time Translation and Refresh Suggestions
        this.onSentenceChanged(newSentence);
    }

    /**
     * Centralized pipeline called whenever sentence text changes
     */
    onSentenceChanged(sentence, force = false) {
        const rawText = String(sentence || '');
        const analysis = this.filterText(rawText);
        let effectiveRaw = rawText;
        if (analysis.blocked) {
            // Never feed bad content to the translator, completions, word
            // suggestions or the display: use the masked text everywhere.
            effectiveRaw = analysis.maskedText;
            if (this.sentenceInput && this.sentenceInput.value !== effectiveRaw) {
                this.applyMaskedSentence(effectiveRaw);
            }
        }
        this.updateSuggestions(effectiveRaw);
        const text = effectiveRaw.trim();
        const lang = this.targetLangSelect?.value || 'English';
        // A trailing space commits a word; punctuation commits a sentence.
        // Otherwise sign-by-sign letter input waits longer for the word to settle.
        const wordBoundary = /\s$|[.!?]$/.test(effectiveRaw);
        const key = JSON.stringify([text, lang, wordBoundary, analysis.blocked]);
        if (force || key !== this.scheduledTranslationKey) {
            this.scheduledTranslationKey = key;
            clearTimeout(this.manualDebounceTimer);
            const requestId = ++this.translationRequestId;
            // Keep only the latest queued text; aborting a browser fetch does
            // not stop a provider request already running on the Flask server.
            this.pendingTranslation = null;
            if (analysis.blocked) {
                // Show only the filter notice, never the original text.
                this.clearFilteredOutput();
                this.renderFilteredOutput();
            } else if (!text) {
                this.clearFilteredOutput();
                this.triggerTranslation(text, lang, requestId, true);
            } else if (lang.toLowerCase() === 'english') {
                // English is the source language, so identity translation is
                // instant and should never consume a provider request.
                this.clearFilteredOutput();
                if (this.translatedBox) this.translatedBox.innerText = text;
                if (this.translationStatus) {
                    this.translationStatus.innerText = 'TRANSLATED · IDENTITY';
                    this.translationStatus.className = 'text-accent-green';
                }
            } else {
                this.clearFilteredOutput();
                if (this.translatedBox) this.translatedBox.innerText = '';
                if (this.translationStatus) {
                    this.translationStatus.innerText = 'TRANSLATING...';
                    this.translationStatus.className = 'text-accent-warning';
                }
                const elapsed = Date.now() - this.lastTranslationRequestAt;
                const rateLimitWait = Math.max(0, this.translationMinIntervalMs - elapsed);
                const quietDelay = wordBoundary
                    ? this.translationDebounceMs
                    : this.translationPartialDebounceMs;
                const delay = force ? 0 : Math.max(quietDelay, rateLimitWait);
                this.manualDebounceTimer = setTimeout(() => {
                    this.triggerTranslation(text, lang, requestId, force);
                }, delay);
            }
        }
        // Contextual sentence autocomplete reacts to the same change, whether
        // it came from the keyboard or from recognised signs.
        if (window.sentenceAutocomplete) window.sentenceAutocomplete.refresh();
    }

    /**
     * Non-blocking translation pipeline with client caching, a quiet-period
     * debounce, one in-flight request, and a minimum request interval.
     */
    async triggerTranslation(text, targetLang, requestId, force = false) {
        if (requestId !== this.translationRequestId) return;

        const sourceAnalysis = this.filterText(text);
        if (sourceAnalysis.blocked) {
            this.renderFilteredOutput();
            return;
        }

        if (!text) {
            this.clearFilteredOutput();
            if (this.translatedBox) this.translatedBox.innerText = 'Start signing...';
            if (this.translationStatus) {
                this.translationStatus.innerText = 'READY';
                this.translationStatus.className = 'text-accent-green';
            }
            return;
        }

        const cacheKey = JSON.stringify([text, targetLang]);
        if (this.translationCache.has(cacheKey)) {
            const cached = this.translationCache.get(cacheKey);
            if (this.filterText(cached).blocked) {
                this.renderFilteredOutput();
                return;
            }
            this.clearFilteredOutput();
            if (this.translatedBox) this.translatedBox.innerText = cached;
            if (this.translationStatus) {
                this.translationStatus.innerText = 'UPDATED (CACHED)';
                this.translationStatus.className = 'text-accent-green';
            }
            return;
        }

        // Never fan out overlapping requests while a sign-by-sign sentence is
        // still being composed. The completion handler below sends the newest
        // queued text once the active request has settled.
        if (this.translationInFlight) {
            this.pendingTranslation = { text, targetLang, requestId, force };
            return;
        }

        if (this.translationStatus) {
            this.translationStatus.innerText = 'TRANSLATING...';
            this.translationStatus.className = 'text-accent-warning';
        }

        const controller = new AbortController();
        this.translationController = controller;
        this.translationInFlight = true;
        this.lastTranslationRequestAt = Date.now();
        const timeout = setTimeout(() => controller.abort(), 15000);
        try {
            const res = await fetch('/api/studio/translate', {
                signal: controller.signal,
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, target_lang: targetLang })
            });
            const data = await res.json().catch(() => ({}));

            // Ignore an older response if the user has already changed the sentence/language.
            if (requestId !== this.translationRequestId) return;

            // The server refuses to translate inappropriate text.
            if (data.blocked === true) {
                this.renderFilteredOutput();
                return;
            }

            if (!res.ok || data.success !== true || !data.translated_text) {
                this.scheduledTranslationKey = null;
                const reason = data.error || `HTTP ${res.status}`;
                if (this.translationStatus) {
                    this.translationStatus.innerText = `FAILED: ${reason}`;
                    this.translationStatus.className = 'text-accent-danger';
                }
                console.error('Translation failed:', reason);
                return;
            }

            // A provider translation is still user-visible: never display bad
            // content even if it arrived from an external service.
            const translatedAnalysis = this.filterText(data.translated_text);
            if (translatedAnalysis.blocked) {
                this.renderFilteredOutput();
                return;
            }

            const translated = data.translated_text;
            if (this.translationCache.size >= 128) {
                this.translationCache.delete(this.translationCache.keys().next().value);
            }
            this.translationCache.set(cacheKey, translated);
            if (this.translatedBox) this.translatedBox.innerText = translated;
            if (this.translationStatus) {
                const providerLabels = {
                    'offline phrasebook': 'OFFLINE',
                    'LibreTranslate': 'LIBRETRANSLATE',
                    'MyMemory': 'MYMEMORY',
                    'Google Translate': 'GOOGLE',
                    'cache': 'CACHED',
                    'identity': 'IDENTITY'
                };
                const provider = providerLabels[data.provider] || data.provider;
                this.translationStatus.innerText = provider && provider !== 'IDENTITY'
                    ? `TRANSLATED · ${provider}`
                    : 'TRANSLATED';
                this.translationStatus.className = 'text-accent-green';
            }
        } catch (err) {
            if (requestId !== this.translationRequestId) return;
            if (this.translationStatus) {
                this.translationStatus.innerText = err.name === 'AbortError'
                    ? 'FAILED: Translation timed out'
                    : 'FAILED: Check internet / server';
                this.translationStatus.className = 'text-accent-danger';
            }
            this.scheduledTranslationKey = null;
            console.error('Translation request error:', err);
        } finally {
            clearTimeout(timeout);
            if (this.translationController === controller) this.translationController = null;
            this.translationInFlight = false;

            const pending = this.pendingTranslation;
            this.pendingTranslation = null;
            if (pending && pending.requestId === this.translationRequestId) {
                const remaining = pending.force
                    ? 0
                    : Math.max(0, this.translationMinIntervalMs - (Date.now() - this.lastTranslationRequestAt));
                this.manualDebounceTimer = setTimeout(() => {
                    this.triggerTranslation(pending.text, pending.targetLang, pending.requestId, pending.force);
                }, remaining);
            }
        }
    }

    startPolling() {
        if (this.isPolling) return;
        this.isPolling = true;
        this.fetchStatus();
    }

    stopPolling() {
        this.isPolling = false;
        if (this.timeoutId) {
            clearTimeout(this.timeoutId);
            this.timeoutId = null;
        }
    }

    async fetchStatus() {
        if (!this.isPolling) return;

        const revision = this.sentenceRevision;
        const wasPending = this.pendingSentenceActions > 0;
        try {
            const res = await fetch('/api/studio/status', { cache: 'no-store' });
            if (res.ok) {
                const recData = await res.json();
                this.updateStudioUI(recData, !wasPending && !this.pendingSentenceActions && revision === this.sentenceRevision);
            }
        } catch (err) {
            this.renderPredictionState({
                letter: '--',
                confidence: 0.0,
                status: 'WAITING',
                statusClass: 'text-accent-muted'
            });
        } finally {
            if (this.isPolling) {
                this.timeoutId = setTimeout(() => this.fetchStatus(), this.pollInterval);
            }
        }
    }

    updateStudioUI(recData, syncSentence = true) {
        const leftHandDetected = recData.left_hand_detected === true || recData.hand_detected === true;
        const stablePred = recData.prediction || 'NONE';
        const rawPred = recData.raw_prediction || 'NONE';
        const stableConf = parseFloat(recData.confidence) || 0.0;
        const rawConf = parseFloat(recData.raw_confidence) || 0.0;

        if (!leftHandDetected) {
            this.renderPredictionState({
                letter: '--',
                confidence: 0.0,
                status: 'NO LEFT HAND',
                statusClass: 'text-accent-danger'
            });
        } else if (rawConf < this.confidenceThreshold || rawPred === 'UNKNOWN') {
            this.renderPredictionState({
                letter: '--',
                confidence: rawConf,
                status: 'LOW CONFIDENCE',
                statusClass: 'text-accent-warning'
            });
        } else if (stablePred === 'NONE' || stablePred === 'UNKNOWN') {
            this.renderPredictionState({
                letter: rawPred,
                confidence: rawConf,
                status: 'DETECTING',
                statusClass: 'text-accent-blue'
            });
        } else {
            let statusText = 'STABLE';
            let statusClass = 'text-accent-green';

            if (recData.confirmed_active) {
                statusText = `ADDED: ${recData.last_confirmed}`;
                statusClass = 'text-accent-green';
            } else if (recData.is_confirming) {
                statusText = 'CONFIRMING...';
                statusClass = 'text-accent-warning';
            }

            this.renderPredictionState({
                letter: stablePred,
                confidence: stableConf,
                status: statusText,
                statusClass: statusClass
            });
        }

        // Automatic trigger when right-hand fist commits a new letter
        if (syncSentence && this.sentenceInput && typeof recData.sentence === 'string') {
            let incoming = recData.sentence;
            const incomingAnalysis = this.filterText(incoming);
            if (incomingAnalysis.blocked) {
                incoming = this.applyMaskedSentence(incomingAnalysis.maskedText);
            }
            if (this.sentenceInput.value !== incoming) {
                this.sentenceInput.value = incoming;
                this.updateCounts();
                this.onSentenceChanged(incoming);
            }
        }
    }

    renderPredictionState({ letter, confidence, status, statusClass }) {
        const clampedConf = Math.max(0.0, Math.min(100.0, confidence));

        if (this.signDisplay) {
            this.signDisplay.innerText = letter;
            this.signDisplay.style.color = (letter === '--') ? 'var(--text-muted)' : 'var(--accent-blue)';
        }
        if (this.confDisplay) {
            this.confDisplay.innerText = `${clampedConf.toFixed(1)}%`;
        }
        if (this.confBar) {
            this.confBar.style.width = `${clampedConf}%`;
            if (status.includes('ADDED') || status === 'STABLE') {
                this.confBar.style.backgroundColor = 'var(--accent-green)';
            } else if (status === 'LOW CONFIDENCE' || status === 'NO LEFT HAND') {
                this.confBar.style.backgroundColor = 'var(--accent-red)';
            } else {
                this.confBar.style.backgroundColor = 'var(--accent-blue)';
            }
        }
        if (this.statusDisplay) {
            this.statusDisplay.innerText = status;
            this.statusDisplay.className = statusClass;
        }
    }

    updateCounts() {
        if (!this.sentenceInput) return;
        const text = this.sentenceInput.value;
        const chars = text.length;
        const words = text.trim() ? text.trim().split(/\s+/).length : 0;
        if (this.charCountElem) this.charCountElem.innerText = chars;
        if (this.wordCountElem) this.wordCountElem.innerText = words;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.studioSignManager = new StudioSignManager();
});