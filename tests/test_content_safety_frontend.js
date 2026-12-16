/**
 * Frontend content-safety filter tests.
 *
 * Loads the real static/js/global/content_safety.js in Node with the same
 * policy the server injects into base.html, then verifies that bad words and
 * abusive sentences are blocked/masked while normal sentences pass through.
 * A parity check compares the JavaScript masked output with the Python
 * ContentSafetyService for a mixed sample so both sides stay aligned.
 *
 * Run:  node tests/test_content_safety_frontend.js
 */
'use strict';

const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { execFileSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..');

// Build the policy from the Python service (the single source of truth).
const policyJson = execFileSync(
    'python3',
    [
        '-c',
        'import json; from services.content_safety_service import content_safety_service as s; print(json.dumps(s.client_config()))',
    ],
    { cwd: ROOT }
).toString();
const policy = JSON.parse(policyJson);

global.window = global;
window.GestureForgeContentFilterPolicy = policy;
const source = fs.readFileSync(
    path.join(ROOT, 'static', 'js', 'global', 'content_safety.js'),
    'utf8'
);
vm.runInThisContext(source, { filename: 'content_safety.js' });

const filter = window.GestureForgeContentFilter;
let passed = 0;
let failed = 0;

function check(name, cond, detail) {
    if (cond) {
        passed += 1;
    } else {
        failed += 1;
        console.error('  FAIL - ' + name + (detail === undefined ? '' : ' :: ' + JSON.stringify(detail)));
    }
}

if (!filter) {
    console.error('  FAIL - GestureForgeContentFilter was not installed');
    process.exit(1);
}

// ---- 1. Bad words / obfuscations / bad sentences are blocked + masked ----
const BAD = [
    'fuck you', 'You are an idiot', 'sh1t', 'f*ck', 'f.u.c.k', 'f u c k',
    'fuuuck', 'bitches', 'b!tch', 'asshole', 'bhosdike', 'b h o s d i k e',
    'chutiya', 'gandu', 'madarchod', 'मादरचोद', 'भोसड़ीके', 'ભોસડીકે',
    'wtf', 'c0ck', 'p0rn', 'a$$hole', 'kill yourself', 'i hate you', 'shut up',
    'you are stupid', 'go die',
];
for (const text of BAD) {
    const analysis = filter.analyze(text);
    check('blocked: ' + text, analysis.blocked === true, analysis);
    check('masked: ' + text, /\*/.test(analysis.maskedText), analysis);
    check('isBlocked: ' + text, filter.isBlocked(text) === true);
}

// ---- 2. Clean words and sentences pass untouched ----
const GOOD = [
    'Hello', 'Hello, how are you?', 'I am fine', 'class', 'assess', 'shell',
    'cocktail', 'assassin', 'Where is the bathroom?', 'I need help', 'pass',
    'grass', 'glass', 'mass', 'assume', 'asset', 'document', 'success',
    'hello world', 'good morning', 'I am going home', 'Why are you late?',
    "I'm fine", 'kiss', 'helmet', 'spicy food', 'I love you', 'thank you',
    'welcome', 'shift', 'shirt', 'sheet', 'Hii', 'Peace', 'Okay', 'Stop',
];
for (const text of GOOD) {
    const analysis = filter.analyze(text);
    check('allowed: ' + text, analysis.blocked === false, analysis);
    check('unchanged: ' + text, analysis.maskedText === text, analysis);
}

// ---- 3. Masking keeps the sentence shape (same length, stars in place) ----
const masked = filter.mask('Hello you are an idiot');
check('mask keeps length', masked.length === 'Hello you are an idiot'.length, masked);
check('mask hides the bad word', masked.toLowerCase().indexOf('idiot') === -1, masked);
check('mask keeps clean words', masked.indexOf('Hello') === 0, masked);

// ---- 4. Parity with the Python service ----
const sample = [
    'Hello you are an idiot',
    'I am fine',
    'fuck this shit',
    'Where is my phone?',
    'bhosdike kya kar raha hai',
    'class is good',
    'wtf man',
    'I need water',
];
const pyMasked = JSON.parse(
    execFileSync(
        'python3',
        [
            '-c',
            'import json, sys; from services.content_safety_service import content_safety_service as s; sample = json.loads(sys.argv[1]); print(json.dumps([s.analyze(x).masked_text for x in sample]))',
            JSON.stringify(sample),
        ],
        { cwd: ROOT }
    ).toString()
);
sample.forEach((text, index) => {
    check(
        'parity: ' + text,
        filter.analyze(text).maskedText === pyMasked[index],
        { js: filter.analyze(text).maskedText, py: pyMasked[index] }
    );
});

console.log('\n' + passed + ' passed, ' + failed + ' failed');
process.exit(failed ? 1 : 0);
