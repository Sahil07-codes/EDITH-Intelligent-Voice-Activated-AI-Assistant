"""The assistant name is EDITH; its wake word is NEX, pronounced "next"."""
import re

WAKE_LABEL="NEX"
SPOKEN_WORD="NEXT"
TEXT_ALIASES=frozenset({"next","nex"})
# Text fallback only; the normal wake detector uses the acoustic model.
WAKE_PATTERN=re.compile(r"^(?:next|nex)(?=$|[\s,.!?;:])\s*[,.:;!?]*\s*",re.I)
KEYWORDS_FILE="nex-keywords.txt"
