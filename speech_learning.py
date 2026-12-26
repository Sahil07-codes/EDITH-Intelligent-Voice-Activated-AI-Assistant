"""User-approved text adaptation for the offline speech recognizer.

The recognizer's acoustic weights are not mutated; corrections are explicit,
bounded, case-insensitive phrase replacements, applied once after wake.
"""
import re

MAX_RULES=200
MAX_PHRASE=120
MAX_WORDS=8

def phrase(value):
    if not isinstance(value,str) or any(ord(c)<32 for c in value):
        raise ValueError("Enter a valid phrase")
    value=" ".join(value.split())
    if not value or len(value)>MAX_PHRASE or len(value.split())>MAX_WORDS:
        raise ValueError("Enter 1–8 words (up to 120 characters)")
    if not any(c.isalnum() for c in value):
        raise ValueError("Enter a phrase containing letters or numbers")
    return value

def apply_rules(text,rules):
    if not rules:return text
    mapping={r["heard"].casefold():r["intended"] for r in rules}
    keys=sorted(mapping,key=lambda k:(-len(k),k))
    # Replace exact phrases only, longest match first; no cascading rules.
    # Avoid fuzzy guesses or training on unconfirmed recognition.
    pattern=re.compile(r"(?<!\w)(?:"+"|".join(re.escape(k) for k in keys)+r")(?!\w)",re.I)
    return pattern.sub(lambda m:mapping.get(m.group(0).casefold(),m.group(0)),text)
