"""International Morse and explicit, single-token procedural signs."""

import re
import unicodedata

LETTERS = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        (
            ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- "
            ".--. --.- .-. ... - ..- ...- .-- -..- -.-- --.."
        ).split(),
        strict=True,
    )
)
DIGITS = dict(
    zip(
        "0123456789",
        ("----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----.").split(),
        strict=True,
    )
)
PUNCTUATION = {
    ".": ".-.-.-",
    ",": "--..--",
    "?": "..--..",
    "'": ".----.",
    "/": "-..-.",
    "(": "-.--.",
    ")": "-.--.-",
    ":": "---...",
    "=": "-...-",
    "+": ".-.-.",
    "-": "-....-",
    '"': ".-..-.",
    "@": ".--.-.",
    "!": "-.-.--",
}
# Use one canonical representation for aliases that sound identical.
PROSIGNS = {
    "<AA>": ".-.-",
    "<AR>": ".-.-.",
    "<AS>": ".-...",
    "<BT>": "-...-",
    "<HH>": "........",
    "<KN>": "-.--.",
    "<SK>": "...-.-",
    "<SN>": "...-.",
    "<SOS>": "...---...",
}
ALIASES = {"+": "<AR>", "=": "<BT>", "(": "<KN>", "<VE>": "<SN>"}
MORSE = (
    LETTERS
    | DIGITS
    | {k: v for k, v in PUNCTUATION.items() if k not in ALIASES}
    | PROSIGNS
)
SYMBOLS = (" ", *MORSE)
REVERSE = {code: token for token, code in MORSE.items()}
CALLSIGN = re.compile(r"(?:[A-Z]{1,2}|[0-9][A-Z])[0-9][A-Z]{1,4}(?:/[A-Z0-9]+)?\Z")


def tokens(text: str, *, strict: bool = True) -> list[str]:
    text = unicodedata.normalize("NFKC", text).upper()
    text = text.translate(
        str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
    )
    result = []
    for unit in re.findall(r"<[^<>\s]+>|\s+|.", text):
        if unit.isspace():
            if result and result[-1] != " ":
                result.append(" ")
            continue
        unit = ALIASES.get(unit, unit)
        if unit not in MORSE:
            if strict:
                raise ValueError(f"Unsupported Morse token {unit!r}")
            unit = "�"
        result.append(unit)
    if result and result[-1] == " ":
        result.pop()
    return result
