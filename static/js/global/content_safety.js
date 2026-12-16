/**
 * Browser-side content safety filter (mirror of services/content_safety_service.py).
 *
 * If a user types a bad word or an abusive/threatening sentence, the UI must
 * never display it.  This module provides the same leetspeak / spacing /
 * wildcard / stretch tolerant matching as the Python service so the Studio,
 * Connect chat and Custom Gestures pages can mask or block bad content
 * immediately.  The server always repeats the same check for API safety.
 *
 * Public API (window.GestureForgeContentFilter):
 *   analyze(text)  -> { blocked, matches, maskedText, reason }
 *   isBlocked(text)-> boolean
 *   mask(text)     -> string with every bad span replaced by '*'
 *   messages       -> { blocked, filtered }
 *
 * The blocklist is injected by templates/base.html from the server's
 * ContentSafetyService so there is a single source of truth.
 */
(function () {
    'use strict';

    if (window.GestureForgeContentFilter) {
        return; // Never install twice.
    }

    var policy = window.GestureForgeContentFilterPolicy || {};
    var WORDS = Array.isArray(policy.words) ? policy.words : [];
    var PHRASES = Array.isArray(policy.phrases) ? policy.phrases : [];
    var ALLOWED = Array.isArray(policy.allowed) ? policy.allowed : [];
    var MESSAGES = policy.messages || {
        blocked: 'This message contains inappropriate language and is not displayed.',
        filtered: 'This sentence contains filtered language and is not displayed.'
    };

    var LEET = {
        '0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's', '6': 'g',
        '7': 't', '8': 'b', '9': 'g', '@': 'a', '$': 's', '!': 'i', '|': 'i'
    };
    var SUFFIXES = ['s', 'es', 'ed', 'd', 'ing', 'in', 'er', 'ers', 'y', 'ly', 'z'];
    var MAX_STRETCH = 8;
    var MASKED_PLACEHOLDER = /\*{3,}/;

    // Letters, digits and Unicode combining marks (Indic vowel signs etc.).
    var WORD_CHAR_RE;
    try {
        WORD_CHAR_RE = new RegExp('[\\p{L}\\p{N}\\p{M}]', 'u');
    } catch (error) {
        WORD_CHAR_RE = /[A-Za-z0-9\u00C0-\u024F\u0300-\u036f\u0900-\u097F\u0A80-\u0AFF]/;
    }

    function isWordChar(ch) {
        if (!ch) {
            return false;
        }
        if (ch === '\u200c' || ch === '\u200d') {
            return true;
        }
        return WORD_CHAR_RE.test(ch);
    }

    function fold(value) {
        var text = String(value == null ? '' : value).toLowerCase();
        var out = '';
        for (var i = 0; i < text.length; i++) {
            var ch = text.charAt(i);
            out += Object.prototype.hasOwnProperty.call(LEET, ch) ? LEET[ch] : ch;
        }
        return out;
    }

    // ------------------------------------------------------------------
    // Lexicon (built once from the injected policy)
    // ------------------------------------------------------------------
    var wordSet = {};
    var allowedSet = {};
    var byLength = {};
    var byFirst = {};
    var charSets = {};
    var stretchPatterns = {};
    var phrasesByLength = {};

    function stretchPattern(word) {
        if (!stretchPatterns[word]) {
            var source = '^';
            for (var i = 0; i < word.length; i++) {
                source += word.charAt(i).replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '+';
            }
            stretchPatterns[word] = new RegExp(source + '$');
        }
        return stretchPatterns[word];
    }

    function registerWord(folded) {
        if (!folded || wordSet[folded]) {
            return;
        }
        wordSet[folded] = true;
        if (!byLength[folded.length]) {
            byLength[folded.length] = [];
        }
        byLength[folded.length].push(folded);
        var first = folded.charAt(0);
        if (!byFirst[first]) {
            byFirst[first] = [];
        }
        byFirst[first].push(folded);
        var set = {};
        for (var i = 0; i < folded.length; i++) {
            set[folded.charAt(i)] = true;
        }
        charSets[folded] = set;
    }

    for (var a = 0; a < ALLOWED.length; a++) {
        var allowedWord = fold(String(ALLOWED[a] || '').trim());
        if (allowedWord) {
            allowedSet[allowedWord] = true;
        }
    }
    for (var w = 0; w < WORDS.length; w++) {
        var foldedPolicyWord = fold(String(WORDS[w] || '').trim());
        if (!allowedSet[foldedPolicyWord]) {
            registerWord(foldedPolicyWord);
        }
    }

    function splitWords(text) {
        var words = [];
        var index = 0;
        var length = text.length;
        while (index < length) {
            if (!isWordChar(text.charAt(index))) {
                index += 1;
                continue;
            }
            var start = index;
            while (index < length && isWordChar(text.charAt(index))) {
                index += 1;
            }
            words.push({ start: start, end: index, text: text.slice(start, index) });
        }
        return words;
    }

    for (var p = 0; p < PHRASES.length; p++) {
        var rawWords = splitWords(String(PHRASES[p] || ''));
        var tokens = [];
        for (var t = 0; t < rawWords.length; t++) {
            var foldedWord = fold(rawWords[t].text);
            if (foldedWord) {
                tokens.push(foldedWord);
            }
        }
        if (!tokens.length) {
            continue;
        }
        if (!phrasesByLength[tokens.length]) {
            phrasesByLength[tokens.length] = {};
        }
        phrasesByLength[tokens.length][tokens.join(' ')] = true;
    }

    function matchCore(folded) {
        if (!folded) {
            return '';
        }
        if (folded.indexOf('*') !== -1) {
            var exact = byLength[folded.length] || [];
            for (var i = 0; i < exact.length; i++) {
                var blocked = exact[i];
                var ok = true;
                for (var j = 0; j < folded.length; j++) {
                    var c = folded.charAt(j);
                    if (c !== '*' && c !== blocked.charAt(j)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    return blocked;
                }
            }
            return '';
        }
        if (wordSet[folded]) {
            return folded;
        }
        var candidates = byFirst[folded.charAt(0)] || [];
        for (var k = 0; k < candidates.length; k++) {
            var candidate = candidates[k];
            if (folded.length < candidate.length ||
                folded.length > candidate.length + MAX_STRETCH) {
                continue;
            }
            var chars = charSets[candidate];
            var subset = true;
            for (var m = 0; m < folded.length; m++) {
                if (!chars[folded.charAt(m)]) {
                    subset = false;
                    break;
                }
            }
            if (subset && stretchPattern(candidate).test(folded)) {
                return candidate;
            }
        }
        return '';
    }

    function match(folded) {
        if (allowedSet[folded]) {
            return '';
        }
        var matched = matchCore(folded);
        if (matched) {
            return matched;
        }
        for (var i = 0; i < SUFFIXES.length; i++) {
            var suffix = SUFFIXES[i];
            if (folded.length <= suffix.length || folded.slice(-suffix.length) !== suffix) {
                continue;
            }
            var base = folded.slice(0, -suffix.length);
            if (base.length < 3) {
                continue;
            }
            matched = matchCore(base);
            if (matched) {
                return matched;
            }
        }
        return '';
    }

    // ------------------------------------------------------------------
    // Scanning helpers
    // ------------------------------------------------------------------
    function whitespaceChunks(text) {
        var chunks = [];
        var index = 0;
        var length = text.length;
        while (index < length) {
            while (index < length && /\s/.test(text.charAt(index))) {
                index += 1;
            }
            var start = index;
            while (index < length && !/\s/.test(text.charAt(index))) {
                index += 1;
            }
            if (start < index) {
                chunks.push({ start: start, end: index });
            }
        }
        return chunks;
    }

    function keepsChar(ch) {
        return isWordChar(ch) || ch === '$' || ch === '@';
    }

    function trimChunk(text, start, end) {
        while (start < end && !keepsChar(text.charAt(start))) {
            start += 1;
        }
        while (end > start && !keepsChar(text.charAt(end - 1))) {
            end -= 1;
        }
        return { start: start, end: end };
    }

    function chunkCandidate(text, start, end) {
        var out = '';
        for (var i = start; i < end; i++) {
            var ch = text.charAt(i);
            if (isWordChar(ch) || ch === '*') {
                out += ch;
                continue;
            }
            if (Object.prototype.hasOwnProperty.call(LEET, ch)) {
                out += LEET[ch];
            }
        }
        return out;
    }

    function mergeSpans(spans) {
        spans = spans.slice().sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; });
        var merged = [];
        for (var i = 0; i < spans.length; i++) {
            var span = spans[i];
            if (merged.length && span[0] <= merged[merged.length - 1][1]) {
                var last = merged[merged.length - 1];
                last[1] = Math.max(last[1], span[1]);
            } else {
                merged.push([span[0], span[1]]);
            }
        }
        return merged;
    }

    function maskSpans(text, spans) {
        var merged = mergeSpans(spans);
        if (!merged.length) {
            return text;
        }
        var out = '';
        var cursor = 0;
        for (var i = 0; i < merged.length; i++) {
            var start = Math.max(0, merged[i][0]);
            var end = Math.min(text.length, merged[i][1]);
            if (start < cursor) {
                start = cursor;
            }
            out += text.slice(cursor, start);
            for (var j = start; j < end; j++) {
                out += /\s/.test(text.charAt(j)) ? text.charAt(j) : '*';
            }
            cursor = end;
        }
        out += text.slice(cursor);
        return out;
    }

    // ------------------------------------------------------------------
    // Public analysis
    // ------------------------------------------------------------------
    function analyze(value) {
        var raw = String(value == null ? '' : value);
        if (!raw.trim()) {
            return { blocked: false, matches: [], maskedText: raw, reason: '' };
        }

        var spans = [];
        var matches = [];
        var seen = {};
        var phraseMatched = false;

        function record(match, start, end) {
            if (!seen[match]) {
                seen[match] = true;
                matches.push(match);
            }
            spans.push([start, end]);
        }

        // 1. Abusive / threatening phrases.
        var words = splitWords(raw);
        var foldedWords = [];
        for (var i = 0; i < words.length; i++) {
            foldedWords.push(fold(words[i].text));
        }
        var sizes = Object.keys(phrasesByLength);
        for (var s = 0; s < sizes.length; s++) {
            var size = parseInt(sizes[s], 10);
            if (size > foldedWords.length) {
                continue;
            }
            for (var start = 0; start <= foldedWords.length - size; start++) {
                var windowKey = foldedWords.slice(start, start + size).join(' ');
                if (phrasesByLength[size][windowKey]) {
                    record(windowKey, words[start].start, words[start + size - 1].end);
                    phraseMatched = true;
                }
            }
        }

        // 2. Per-chunk obfuscation-aware word matching.
        var chunks = whitespaceChunks(raw);
        var chunkInfo = [];
        for (var c = 0; c < chunks.length; c++) {
            var trimmed = trimChunk(raw, chunks[c].start, chunks[c].end);
            var candidate = trimmed.start < trimmed.end
                ? chunkCandidate(raw, trimmed.start, trimmed.end)
                : '';
            var folded = fold(candidate);
            var matched = match(folded);
            chunkInfo.push({ start: trimmed.start, end: trimmed.end, candidate: candidate, matched: matched });
            if (matched) {
                record(matched, trimmed.start, trimmed.end);
            }
        }

        // 3. Separated single letters: "f u c k" / "b h o s d i k e".
        var singleRun = [];
        function flushRun(run) {
            if (run.length < 4) {
                return;
            }
            var joined = '';
            for (var j = 0; j < run.length; j++) {
                joined += run[j].candidate;
            }
            var runMatch = match(fold(joined));
            if (runMatch) {
                record(runMatch, run[0].start, run[run.length - 1].end);
            }
        }
        for (var q = 0; q < chunkInfo.length; q++) {
            var info = chunkInfo[q];
            var isSingle = !info.matched && info.candidate.length === 1 &&
                isWordChar(info.candidate) && !/\d/.test(info.candidate);
            if (isSingle) {
                singleRun.push(info);
                continue;
            }
            flushRun(singleRun);
            singleRun = [];
        }
        flushRun(singleRun);

        var maskedText = maskSpans(raw, spans);
        var blocked = matches.length > 0;
        var reason = phraseMatched ? 'inappropriate phrase' : (matches.length ? 'inappropriate word' : '');
        if (MASKED_PLACEHOLDER.test(raw)) {
            blocked = true;
            reason = reason || 'filtered placeholder';
        }
        return {
            blocked: blocked,
            matches: matches,
            maskedText: maskedText,
            reason: reason
        };
    }

    function isBlocked(value) {
        return analyze(value).blocked;
    }

    function mask(value) {
        return analyze(value).maskedText;
    }

    window.GestureForgeContentFilter = {
        analyze: analyze,
        isBlocked: isBlocked,
        mask: mask,
        messages: MESSAGES
    };
})();
