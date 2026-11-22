"""Text -> speakable pieces for HaloVoiceStudio's speech jobs (no GPU, no network).

VENDORED: this module is a verbatim copy (2026-11-15) of code the user wrote in three other places, assembled here so HaloVoiceStudio
is self-contained (a standalone copy).  Fixes made there do not
flow here; fix both if it matters.  Sources:
  * tts_script.py   clean_document, expand_numbers, glossary, acronyms
    (+ repair_thai_orthographic_order from its pdf_to_text.py)
  * chunker.py                      Thai/English break finder (crfcut sentences, newmm words)
  * tts.py                          split_for_tts (piece sizing, Latin-word isolation)
  * text_to_speech.py  piece merging, pause table, language mix
Runs in the vox_tts_v2 conda env (pythainlp needed for number words and Thai sentence/word breaks).
"""
from __future__ import annotations

import functools
import html
import re
import unicodedata


_THAI_SARA_AM_BEFORE_TONE_RE = re.compile(r"\u0E33([\u0E48-\u0E4B])")


def repair_thai_orthographic_order(text: str) -> str:
    """Deterministic Thai mark-order repair (ำ after a tone mark -> tone mark after ำ); from the earlier pipeline pdf_to_text.py."""
    return _THAI_SARA_AM_BEFORE_TONE_RE.sub(lambda match: match.group(1) + "ำ", text)

_PAIYANNOI_ETC_RE = re.compile(r"ฯลฯ")
_PAIYANNOI_RE = re.compile(r"ฯ")
_FRONT_MATTER_RE = re.compile(r"\A﻿?---[ \t]*\n.*?\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.S)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?")
_QUOTE_RE = re.compile(r"^\s{0,3}(?:>\s?)+")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_FOOTNOTE_RE = re.compile(r"\[\^[^\]]+\]")
_AUTOLINK_RE = re.compile(r"<(?:https?://|mailto:)[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]]+", re.I)
_CODE_SPAN_RE = re.compile(r"`+([^`]+)`+")
_BOLD_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_ITALIC_STAR_RE = re.compile(r"(?<![*\w])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![*\w])")
_ITALIC_UNDER_RE = re.compile(r"(?<![_\w])_(?=\S)([^_\n]+?)(?<=\S)_(?![_\w])")
_STRIKE_RE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿⬀-⯿︀-️​-‏⁠­]"
)
_PERCENT_RE = re.compile(r"(\d(?:[\d,]*\d)?(?:\.\d+)?)\s*%")
_SPACED_DASH_RE = re.compile(r"\s+[—–―]+\s+|\s*[—―]{1,2}\s*")
_MULTISPACE_RE = re.compile(r"[ \t 　]+")
_TERMINAL_RE = re.compile(r"[.!?…:;)\]”’\"'»。！？]\s*$")
_THAI_RE = re.compile(r"[฀-๿]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _strip_paiyannoi(text: str) -> str:
    return _PAIYANNOI_RE.sub("", _PAIYANNOI_ETC_RE.sub("และอื่น ๆ", text))


def _is_latin_dominant(text: str) -> bool:
    latin = len(_LATIN_RE.findall(text))
    thai = len(_THAI_RE.findall(text))
    return latin > thai


def clean_inline(text: str, counters: dict[str, int] | None = None) -> str:
    """Markdown inline syntax and noise -> plain sentence text."""
    c = counters if counters is not None else {}

    def drop(pattern: re.Pattern, key: str, repl: str = "") -> None:
        nonlocal text
        text, n = pattern.subn(repl, text)
        if n:
            c[key] = c.get(key, 0) + n

    text = html.unescape(text)
    drop(_IMAGE_RE, "images")
    drop(_LINK_RE, "links", r"\1")
    drop(_REF_LINK_RE, "links", r"\1")
    drop(_FOOTNOTE_RE, "footnotes")
    drop(_AUTOLINK_RE, "urls")
    drop(_URL_RE, "urls")
    drop(_HTML_TAG_RE, "html_tags")
    drop(_CODE_SPAN_RE, "code_spans", r"\1")
    drop(_BOLD_RE, "emphasis", r"\2")
    drop(_ITALIC_STAR_RE, "emphasis", r"\1")
    drop(_ITALIC_UNDER_RE, "emphasis", r"\1")
    drop(_STRIKE_RE, "emphasis", r"\1")
    drop(_EMOJI_RE, "symbols")
    text = _SPACED_DASH_RE.sub(", ", text)
    text = _PERCENT_RE.sub(r"\1 เปอร์เซ็นต์", text)
    text = unicodedata.normalize("NFC", text)
    text = _strip_paiyannoi(text)
    text = repair_thai_orthographic_order(text)
    text = _MULTISPACE_RE.sub(" ", text).strip()
    # A comma left dangling by an removed fragment ("... , ,") reads as a stutter.
    text = re.sub(r"\s*,(?:\s*,)+", ",", text)
    text = re.sub(r"^[,;:\s]+|[\s,;:]+$", "", text) if text else text
    return text


def _table_cells(line: str) -> list[str]:
    inner = line.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    return [cell.strip() for cell in inner.split("|")]


def clean_document(raw: str, *, markdown: bool = True) -> tuple[list[str], dict[str, int]]:
    """Return (spoken paragraphs, counters).

    `markdown=False` keeps the structural rules (a blank line ends a paragraph)
    but does not interpret `#`, `*`, tables or fences, since a .txt file can
    legitimately start a line with those characters.
    """
    counters: dict[str, int] = {}
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    if markdown:
        text = _FRONT_MATTER_RE.sub("", text, count=1)
        text, n = _HTML_COMMENT_RE.subn("", text)
        if n:
            counters["comments"] = n
    lines = text.split("\n")

    paragraphs: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        joined = " ".join(part.strip() for part in buffer if part.strip())
        buffer.clear()
        cleaned = clean_inline(joined, counters) if markdown else _plain_inline(joined)
        if cleaned and any(ch.isalnum() for ch in cleaned):
            paragraphs.append(cleaned)

    def emit(block: str) -> None:
        flush()
        cleaned = clean_inline(block, counters) if markdown else _plain_inline(block)
        if cleaned and any(ch.isalnum() for ch in cleaned):
            paragraphs.append(cleaned)

    fence: str | None = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if markdown:
            if fence is not None:
                if stripped.startswith(fence):
                    fence = None
                continue
            if stripped.startswith(("```", "~~~")):
                fence = stripped[:3]
                counters["code_blocks"] = counters.get("code_blocks", 0) + 1
                flush()
                continue
        if not stripped:
            flush()
            continue
        if markdown:
            if _HR_RE.match(line):
                flush()
                continue
            heading = _HEADING_RE.match(line)
            if heading:
                emit(heading.group(1))
                continue
            nxt = lines[index + 1] if index + 1 < len(lines) else ""
            if "|" in line and (_TABLE_SEP_RE.match(nxt) or line.lstrip().startswith("|")):
                if _TABLE_SEP_RE.match(line):
                    continue
                cells = [cell for cell in _table_cells(line) if cell]
                emit(", ".join(cells))
                counters["table_rows"] = counters.get("table_rows", 0) + 1
                continue
            line = _QUOTE_RE.sub("", line)
            if _LIST_RE.match(line):
                emit(_LIST_RE.sub("", line, count=1))
                continue
        # Plain prose line: join a hard-wrapped Latin sentence, otherwise each
        # line is its own paragraph (Thai text is not hard-wrapped in practice).
        if buffer and _is_latin_dominant(buffer[-1]) and not _TERMINAL_RE.search(buffer[-1]):
            buffer.append(line)
        else:
            flush()
            buffer.append(line)
    flush()
    return paragraphs, counters


def _plain_inline(text: str) -> str:
    text = _URL_RE.sub("", html.unescape(text))
    text = _EMOJI_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _strip_paiyannoi(text)
    text = repair_thai_orthographic_order(text)
    return _MULTISPACE_RE.sub(" ", text).strip()



# ── fixed Thai readings for common English terms ────────────────────────────
# The local LLM transliterates leftovers, but it is not reliable on the common
# ones (measured: ChatGPT -> "แชลต์จีพีที", an extra ล that F5 then mispronounced).
# A fixed table is applied first; the LLM only sees what is still Latin.  Users can
# extend/override it with workspace/text_to_speech/glossary.json ({"Term": "คำอ่าน"}).
DEFAULT_GLOSSARY: dict[str, str] = {
    "ChatGPT": "แชตจีพีที", "GPT": "จีพีที", "OpenAI": "โอเพนเอไอ", "AI": "เอไอ", "API": "เอพีไอ",
    "PDF": "พีดีเอฟ", "URL": "ยูอาร์แอล", "USB": "ยูเอสบี", "Excel": "เอ็กเซล", "PowerPoint": "พาวเวอร์พอยต์",
    "Google": "กูเกิล", "Gmail": "จีเมล", "YouTube": "ยูทูบ", "Facebook": "เฟซบุ๊ก", "Instagram": "อินสตาแกรม",
    "TikTok": "ติ๊กต็อก", "Telegram": "เทเลแกรม", "iPhone": "ไอโฟน", "iPad": "ไอแพด", "Android": "แอนดรอยด์",
    "Windows": "วินโดวส์", "Python": "ไพธอน", "Wi-Fi": "ไวไฟ", "WiFi": "ไวไฟ", "SQL": "เอสคิวแอล",
    "Claude": "คล็อด", "Gemini": "เจมินี", "ETF": "อีทีเอฟ", "GDP": "จีดีพี", "CPI": "ซีพีไอ", "IPO": "ไอพีโอ",
    "ATM": "เอทีเอ็ม", "KPI": "เคพีไอ", "CEO": "ซีอีโอ", "HR": "เอชอาร์", "IT": "ไอที", "SMS": "เอสเอ็มเอส",
    "QR": "คิวอาร์", "TV": "ทีวี", "PIN": "พิน", "OTP": "โอทีพี", "NFT": "เอ็นเอฟที", "Bitcoin": "บิตคอยน์",
    # ALL-CAPS names people say as words, which the letter-by-letter rule would spell out
    "NASA": "นาซา", "ASEAN": "อาเซียน", "FIFA": "ฟีฟ่า", "OPEC": "โอเปก", "COVID": "โควิด", "LINE": "ไลน์",
    "UNESCO": "ยูเนสโก", "REIT": "รีท", "NATO": "นาโต", "WHO": "ดับเบิลยูเอชโอ", "UFO": "ยูเอฟโอ",
    "kg": "กิโลกรัม", "km": "กิโลเมตร", "cm": "เซนติเมตร", "mm": "มิลลิเมตร", "GB": "กิกะไบต์",
    "MB": "เมกะไบต์", "TB": "เทราไบต์", "USD": "ดอลลาร์สหรัฐ", "THB": "บาท",
    # tech and platform brands
    "Apple": "แอปเปิล", "Microsoft": "ไมโครซอฟท์", "Amazon": "อเมซอน", "Meta": "เมตา", "Netflix": "เน็ตฟลิกซ์",
    "Spotify": "สปอติฟาย", "Uber": "อูเบอร์", "Grab": "แกร็บ", "Shopee": "ช้อปปี้", "Lazada": "ลาซาด้า",
    "Tesla": "เทสลา", "Nvidia": "เอ็นวิเดีย", "Intel": "อินเทล", "Samsung": "ซัมซุง", "Huawei": "หัวเว่ย",
    "Xiaomi": "เสียวหมี่", "Sony": "โซนี่", "Nintendo": "นินเทนโด", "PlayStation": "เพลย์สเตชัน", "Xbox": "เอกซ์บอกซ์",
    "Zoom": "ซูม", "Slack": "สแล็ก", "Notion": "โนชั่น", "Figma": "ฟิกม่า", "Canva": "แคนวา", "Docker": "ด็อกเกอร์",
    "GitHub": "กิตฮับ", "Linux": "ลินุกซ์", "Ubuntu": "อูบุนตู", "Chrome": "โครม", "Safari": "ซาฟารี",
    "Firefox": "ไฟร์ฟอกซ์", "WhatsApp": "วอตส์แอป", "WeChat": "วีแชต", "Discord": "ดิสคอร์ด", "Twitter": "ทวิตเตอร์",
    "Pinterest": "พินเทอเรสต์", "LinkedIn": "ลิงก์อิน", "Reddit": "เรดดิต", "Twitch": "ทวิช", "Binance": "ไบแนนซ์",
    "Coinbase": "คอยน์เบส", "Ethereum": "อีเธอเรียม", "Blockchain": "บล็อกเชน", "Robinhood": "โรบินฮู้ด",
    "Nasdaq": "แนสแด็ก", "Photoshop": "โฟโต้ช็อป", "Illustrator": "อิลลัสเตรเตอร์", "Outlook": "เอาต์ลุก",
    "OneDrive": "วันไดรฟ์", "Dropbox": "ดรอปบอกซ์", "WordPress": "เวิร์ดเพรส", "Wikipedia": "วิกิพีเดีย",
    "Siri": "ซิริ", "Alexa": "อเล็กซา", "Bluetooth": "บลูทูธ", "Copilot": "โคไพลอต", "Midjourney": "มิดเจอร์นีย์",
    "DeepSeek": "ดีปซีก", "Anthropic": "แอนโทรปิก", "Yahoo": "ยาฮู", "Alibaba": "อาลีบาบา", "Tencent": "เทนเซนต์",
    "Bloomberg": "บลูมเบิร์ก", "Reuters": "รอยเตอร์ส", "Forbes": "ฟอร์บส์", "Bing": "บิง",
    "Tableau": "แทบโล", "Kubernetes": "คูเบอร์เนทีส", "Shazam": "ชาแซม", "Kindle": "คินเดิล", "Roblox": "โรบล็อกซ์",
    "Fitbit": "ฟิตบิต", "Lazada": "ลาซาด้า", "Python": "ไพธอน",
    # everyday loanwords written in Latin
    "online": "ออนไลน์", "offline": "ออฟไลน์", "email": "อีเมล", "internet": "อินเทอร์เน็ต", "website": "เว็บไซต์",
    "app": "แอป", "podcast": "พอดแคสต์", "startup": "สตาร์ทอัพ", "marketing": "มาร์เก็ตติ้ง", "content": "คอนเทนต์",
    "blog": "บล็อก", "link": "ลิงก์", "click": "คลิก", "dividend": "ดิวิเดนด์", "index": "อินเด็กซ์",
    # investing: people, firms, instruments
    "Buffett": "บัฟเฟตต์", "Munger": "มังเกอร์", "Berkshire": "เบิร์กเชียร์", "Hathaway": "แฮทะเวย์",
    "Bogle": "โบเกิล", "Vanguard": "แวนการ์ด", "Graham": "เกรแฮม", "Dalio": "ดาลิโอ", "Lynch": "ลินช์",
    "Fed": "เฟด", "Powell": "พาวเวลล์", "Trump": "ทรัมป์", "Musk": "มัสก์", "Elon": "อีลอน", "Jobs": "จ็อบส์",
    "Gates": "เกตส์", "Bezos": "เบโซส", "Zuckerberg": "ซักเคอร์เบิร์ก", "Warren": "วอร์เรน", "Charlie": "ชาร์ลี",
    "SET": "เซ็ต", "SET50": "เซ็ตห้าสิบ", "SET100": "เซ็ตหนึ่งร้อย", "S&P": "เอสแอนด์พี", "Dow": "ดาว",
}


def apply_glossary(text: str, extra: dict[str, str] | None = None) -> tuple[str, int]:
    """Replace whole-token Latin terms with their fixed Thai reading.  Longest
    terms first so "ChatGPT" wins over "GPT"; case-insensitive for words, exact
    for 1-3 letter acronyms so "it" in prose is never read as "ไอที"."""
    table = dict(DEFAULT_GLOSSARY)
    for term, reading in (extra or {}).items():
        if isinstance(term, str) and isinstance(reading, str) and term.strip() and reading.strip():
            table[term.strip()] = reading.strip()
    count = 0
    for term in sorted(table, key=len, reverse=True):
        flags = 0 if (len(term) <= 3 and term.isupper()) else re.IGNORECASE
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", flags)
        text, n = pattern.subn(table[term], text)
        count += n
    return text, count


# ── acronyms and unknown English terms ──────────────────────────────────────
# Order of resolution: fixed glossary -> acronym letter rule -> local 2B model.
# The rule beats the model on acronyms (the 2B wrote "SCB" as "ซีซีบี"/"ส.ค.บ.").

LETTER_NAMES = {
    "A": "เอ", "B": "บี", "C": "ซี", "D": "ดี", "E": "อี", "F": "เอฟ", "G": "จี", "H": "เอช", "I": "ไอ",
    "J": "เจ", "K": "เค", "L": "แอล", "M": "เอ็ม", "N": "เอ็น", "O": "โอ", "P": "พี", "Q": "คิว", "R": "อาร์",
    "S": "เอส", "T": "ที", "U": "ยู", "V": "วี", "W": "ดับเบิลยู", "X": "เอ็กซ์", "Y": "วาย", "Z": "แซด",
}
_ACRONYM_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,6})(?![A-Za-z])(\d*)")
_LETTER_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z])(\d{1,3})(?![A-Za-z0-9])")
_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'’][A-Za-z0-9]+)*")


def spell_acronyms(text: str) -> tuple[str, int]:
    """ALL-CAPS runs of 2-6 letters (SCB, RMF, SET50) and letter+digit tags (v3)
    are read letter by letter, the way Thai speakers read them."""
    count = 0

    def acronym(match: re.Match) -> str:
        nonlocal count
        count += 1
        spoken = "".join(LETTER_NAMES[ch] for ch in match.group(1))
        return f"{spoken} {match.group(2)}" if match.group(2) else spoken

    def tag(match: re.Match) -> str:
        nonlocal count
        count += 1
        return f"{LETTER_NAMES[match.group(1).upper()]} {match.group(2)}"

    text = _ACRONYM_RE.sub(acronym, text)
    return _LETTER_DIGIT_RE.sub(tag, text), count


_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_MAX_NUMBER_DIGITS = 15  # num_to_thaiword is exact far beyond this; a longer run is an id or a card number


def expand_numbers(text: str) -> tuple[str, int]:
    """Arabic numbers -> Thai number words, for voices that misread digits (OmniVoice read "1,420" as
    nonsense and scored CER 10.1% against 3.6% once the numbers were words; 2026-11-15 A/B).  A leading-zero
    run (phone, id) or a very long run is read digit by digit.  Without pythainlp the text is left as it is."""
    try:
        from pythainlp.util import num_to_thaiword
    except ImportError:
        return text, 0
    count = 0

    def digits(run: str) -> str:
        return "".join(num_to_thaiword(int(ch)) for ch in run)

    def convert(match: re.Match) -> str:
        nonlocal count
        count += 1
        whole, _, fraction = match.group().replace(",", "").partition(".")
        if (len(whole) > 1 and whole.startswith("0")) or len(whole) > _MAX_NUMBER_DIGITS:
            spoken = digits(whole)
        else:
            spoken = num_to_thaiword(int(whole))
        if fraction:
            spoken = f"{spoken}จุด{digits(fraction)}"
        # a number glued to Latin letters ("SET50", "3D") must not fuse with the English word it sits next to
        text_before = match.string[:match.start()]
        text_after = match.string[match.end():]
        lead = " " if text_before[-1:].isascii() and text_before[-1:].isalpha() else ""
        trail = " " if text_after[:1].isascii() and text_after[:1].isalpha() else ""
        return f"{lead}{spoken}{trail}"

    return _NUMBER_RE.sub(convert, text), count


_MAI_YAMOK = "ๆ"
_THAI_WORD_RE = re.compile(r"[ก-๎]+")


@functools.lru_cache(maxsize=1)
def _thai_dictionary() -> frozenset:
    from pythainlp.corpus import thai_words
    return frozenset(thai_words())


def _repeated_part(word: str) -> str:
    """What "ๆ" repeats after `word`. newmm keeps some compounds as one dictionary word ("บ้านเล็ก", "เด็กเล็ก"), but the mark
    repeats only their last word: "หมู่บ้านเล็ก ๆ" is "...เล็กเล็ก", not "...บ้านเล็กบ้านเล็ก" (2026-11-20). So a word that splits wholly
    into other dictionary words (2+ letters each, fewest pieces) repeats its last piece; a single word ("หลาย", not "ห"+"ลาย") and a
    "<noun>หนึ่ง" phrase ("วันหนึ่ง ๆ" = every single day) repeat whole."""
    words = _thai_dictionary()
    n = len(word)
    best: list = [None] * (n + 1)
    best[0] = []
    for i in range(n):
        if best[i] is None:
            continue
        for j in range(i + 2, n + 1):
            piece = word[i:j]
            if piece != word and piece in words and (best[j] is None or len(best[i]) + 1 < len(best[j])):
                best[j] = best[i] + [piece]
    parts = best[n]
    if not parts or len(parts) < 2 or parts[-1] == "หนึ่ง":
        return word
    return parts[-1]


def expand_mai_yamok(text: str) -> tuple[str, int]:
    """Thai repetition mark -> the repeated word ("ค่อยๆ" -> "ค่อยค่อย", "และอื่น ๆ" -> "และอื่นอื่น").

    OmniVoice misreads "ๆ" (user heard it 2026-11-16; Whisper heard "ค่อยๆ" as "ค่อยยี่" or lost the word).  The word in front of the
    mark is found with pythainlp's newmm tokenizer, which returns either one token ("ค่อยๆ", "ต่างๆ") or the word and a bare "ๆ"
    ("เล็ก", "ๆ"); both shapes are handled.  A mark with no Thai word before it is dropped.  Without pythainlp the text is unchanged."""
    if _MAI_YAMOK not in text:
        return text, 0
    try:
        from pythainlp.tokenize import word_tokenize
    except ImportError:
        return text, 0
    out: list[str] = []
    count = 0
    for tok in word_tokenize(text, engine="newmm", keep_whitespace=True):
        if _MAI_YAMOK not in tok:
            out.append(tok)
            continue
        head, _, tail = tok.partition(_MAI_YAMOK)
        if head.strip():  # "ค่อยๆ" in one token
            word = _THAI_WORD_RE.findall(head)
            out.append(head.rstrip() + (_repeated_part(word[-1]) if word else ""))
            count += 1 if word else 0
        else:  # bare "ๆ": repeat the last Thai word, dropping the space between ("อื่น ๆ")
            while out and not out[-1].strip():
                out.pop()
            word = _THAI_WORD_RE.findall(out[-1]) if out else []
            if word:
                out.append(_repeated_part(word[-1]))
                count += 1
        if tail:
            rest, n = expand_mai_yamok(tail)
            out.append(rest)
            count += n
    return "".join(out), count


def find_unknown_terms(paragraphs: list[str]) -> list[str]:
    """Unique Latin words still present, in order of first appearance."""
    seen: dict[str, None] = {}
    for paragraph in paragraphs:
        for match in _TERM_RE.finditer(paragraph):
            token = match.group()
            if len(token) >= 2 and token not in seen:
                seen[token] = None
    return list(seen)


def replace_terms(text: str, readings: dict[str, str]) -> str:
    """Whole-token, case-exact replacement; longest terms first."""
    if not readings:
        return text
    alternation = "|".join(re.escape(term) for term in sorted(readings, key=len, reverse=True))
    pattern = re.compile(r"(?<![A-Za-z0-9])(?:" + alternation + r")(?![A-Za-z0-9])")
    return pattern.sub(lambda m: readings[m.group()], text)


_THAI_READING_RE = re.compile(r"^[\u0E01-\u0E4E ]{1,40}$")


def clean_reading(term: str, reading: object) -> str | None:
    """Accept a model-proposed Thai reading only if it is Thai letters and marks."""
    if not isinstance(reading, str):
        return None
    candidate = unicodedata.normalize("NFC", _strip_paiyannoi(reading)).strip()
    candidate = _MULTISPACE_RE.sub(" ", candidate)
    if not _THAI_READING_RE.match(candidate) or not re.search(r"[\u0E01-\u0E2E]", candidate):
        return None
    if len(candidate) > 5 * len(term) + 8:
        return None
    return candidate


# ═══ from chunker.py ══════════════════════════════════════════════
_PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n")
_SENTENCE_END_RE = re.compile(r"[.!?…][\"')\]]?(?=\s|$)")
_CLAUSE_PAUSE_RE = re.compile(r"[,;:—](?=\s|$|[\u0E00-\u0E7F])")
_THAI_RANGE = range(0x0E00, 0x0E7F + 1)
_HARD_CAP = 1000
CHUNK_WINDOW_MIN = 0  # chunker's default window; split_for_tts always passes window_min, so it is never consulted


def detect_lang(text: str) -> str:
    """Thai-codepoint ratio of alphabetic chars > 0.25 -> "th", else "en"."""
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return "en"
    thai = sum(1 for c in alpha if ord(c) in _THAI_RANGE)
    return "th" if thai / len(alpha) > 0.25 else "en"



def _find_break(
    text: str, target: int, window_min: int | None = None, with_tier: bool = False,
) -> int | tuple[int, str]:
    """2026-07-12: prefer a human-like pause over a raw char-count cut.
    Builds ranked tiers of candidate cut offsets (strongest pause signal
    first) over text[:limit], then hands off to _pick_break() to choose.

    `window_min` overrides the default [min(CHUNK_WINDOW_MIN, target), target]
    search window — needed by callers whose target is far below
    CHUNK_WINDOW_MIN (e.g. tts._split_for_tts's sub-chunking), where the
    default would otherwise collapse to a single point instead of a real
    range. chunk() (the 700-char book chunker) never passes this, so its
    behavior is unchanged.

    `with_tier=True` returns (cut, boundary_kind): paragraph, sentence,
    clause, word, or forced. The cut offset itself is identical either way
    (same _pick_break decision); naming the kind lets TTS give F5 a matching
    breath pause without turning every clause into a separate short request."""
    limit = min(len(text), _HARD_CAP)
    window = text[:limit]
    lang = detect_lang(window)
    tiers = _en_pause_tiers(window) if lang == "en" else _thai_pause_tiers(window)
    tier_names = ("paragraph", "sentence", "clause", "word")
    effective_window_min = window_min if window_min is not None else min(CHUNK_WINDOW_MIN, target)
    cut, tier_idx = _pick_break(tiers, target, effective_window_min, limit)
    boundary_kind = tier_names[tier_idx] if tier_idx < len(tier_names) else "forced"
    return (cut, boundary_kind) if with_tier else cut


def _pick_break(tiers: list[list[int]], target: int, window_min: int, limit: int) -> tuple[int, int]:
    """tiers = ranked candidate-offset lists, strongest signal first. Prefer
    the strongest tier with a candidate inside [window_min, target]; if none
    of the tiers has one, fall back tier-by-tier to the best candidate at or
    before target (still capped at target); only if literally no tier has
    any candidate at or before target (degenerate: e.g. one giant token with
    no space/punctuation anywhere) does the cut move past target, and even
    then only as far as the earliest candidate beyond it, else `limit`.
    Returns (cut, index of the tier that supplied it; len(tiers) if none)."""
    for tier_idx, ends in enumerate(tiers):
        in_window = [e for e in ends if window_min <= e <= target]
        if in_window:
            return in_window[-1], tier_idx
    for tier_idx, ends in enumerate(tiers):
        at_or_before = [e for e in ends if e <= target]
        if at_or_before:
            return at_or_before[-1], tier_idx
    for tier_idx, ends in enumerate(tiers):
        if ends:
            return ends[0], tier_idx
    return limit, len(tiers)


def _en_pause_tiers(window: str) -> list[list[int]]:
    paragraph_ends = _paragraph_ends(window)
    sentence_ends = [m.end() for m in _SENTENCE_END_RE.finditer(window)]
    clause_ends = [m.end() for m in _CLAUSE_PAUSE_RE.finditer(window)]
    space_ends = [m.end() for m in re.finditer(r" ", window)]
    return [paragraph_ends, sentence_ends, clause_ends, space_ends]


def _thai_pause_tiers(window: str) -> list[list[int]]:
    # Thai has no mandatory whitespace after punctuation, but translated prose
    # often carries explicit commas/colons. Rank paragraph, terminal/CRF
    # sentence, and clause marks before newmm word boundaries so the model gets
    # the original punctuation plus a matching splice pause.
    sentence_ends = sorted(set(
        [m.end() for m in _SENTENCE_END_RE.finditer(window)] + _thai_sentence_ends(window)
    ))
    clause_ends = [m.end() for m in _CLAUSE_PAUSE_RE.finditer(window)]
    return [_paragraph_ends(window), sentence_ends, clause_ends, _thai_word_boundaries(window)]


def _paragraph_ends(window: str) -> list[int]:
    return [m.end() for m in _PARAGRAPH_BREAK_RE.finditer(window)]


def _thai_sentence_ends(window: str) -> list[int]:
    try:
        from pythainlp.tokenize import sent_tokenize
        sents = sent_tokenize(window, engine="crfcut")
    except Exception:
        return []
    ends, pos = [], 0
    for s in sents[:-1]:  # last piece's end == len(window), not a real internal boundary
        pos += len(s)
        ends.append(pos)
    return ends


def _thai_word_boundaries(window: str) -> list[int]:
    from pythainlp.tokenize import word_tokenize
    tokens = word_tokenize(window, engine="newmm", keep_whitespace=True)
    boundaries, pos = [], 0
    for tok in tokens:
        pos += len(tok)
        boundaries.append(pos)
    return boundaries


# ═══ from tts.py ═══════════════════════════════════════════════════
_MIN_TAIL_CHARS = 40  # a trailing remainder shorter than this gets synthesized
# with zero surrounding context to establish prosody — observed concretely:
# a 651-char paragraph split at target=130 left a bare 6-char final piece
# ("ขวาน" alone, 0.52s of audio, no preceding words in that generate() call).
# Merge it back into the previous piece rather than shipping it standalone.

_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.#'’/-]*[.,!?;:]*")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

_MIN_ISOLATED_PIECE_CHARS = 5  # 2026-07-13: an isolated Latin token shorter
# than this synthesizes as near-silence on F5-TH-V2 with zero surrounding
# context — measured directly: a standalone "AI" (2 chars) request returned
# audio with max amplitude 1/32767 (silent) at nfe_step 8, 16, and 32 alike,
# while "GPT-5" (5 chars) and "OpenAI" (6 chars) synthesize audibly once
# they carry at least this much text. Only Latin tokens are folded — Thai
# gap pieces are left untouched regardless of length, since merging those
# too would glom whole sentences back together and defeat the isolation
# that was already A/B-validated for pronunciation clarity.


def _merge_short_latin_pieces(pieces: list[tuple[str, bool]]) -> list[str]:
    """Fold a too-short Latin token into an adjacent piece for context."""
    merged: list[str] = []
    for text_piece, is_latin in pieces:
        short = is_latin and len(text_piece) < _MIN_ISOLATED_PIECE_CHARS
        if short and merged:
            merged[-1] = f"{merged[-1]} {text_piece}"
        else:
            merged.append(text_piece)
    if len(merged) > 1 and pieces[0][1] and len(pieces[0][0]) < _MIN_ISOLATED_PIECE_CHARS:
        merged[0:2] = [f"{merged[0]} {merged[1]}"]
    return merged


def _split_latin_words(text: str) -> list[str]:
    """Split Latin words into isolated pieces while retaining surrounding text."""
    pieces: list[tuple[str, bool]] = []  # (text, is_latin_token)
    cursor = 0
    for match in _LATIN_WORD_RE.finditer(text):
        gap = text[cursor:match.start()].strip()
        token = match.group()
        if gap:
            if any(char.isalnum() for char in gap):
                pieces.append((gap, False))
            else:
                token = f"{gap}{token}"
        pieces.append((token, True))
        cursor = match.end()
    tail = text[cursor:].strip()
    if tail:
        if any(char.isalnum() for char in tail) or not pieces:
            pieces.append((tail, False))
        else:
            prev_text, prev_is_latin = pieces[-1]
            pieces[-1] = (f"{prev_text}{tail}", prev_is_latin)
    if not pieces:
        return [text.strip()]
    return _merge_short_latin_pieces(pieces)


def _split_for_tts(
    text: str, target: int, split_latin_words: bool = False, window_min: int | None = None,
    with_tiers: bool = False,
) -> list[str] | list[tuple[str, str]]:
    """Break text into ~target-char pieces using the same word-boundary-aware
    logic as chunker.chunk(), then merge undersized trailing context.

    `window_min` searches for a pause point within [window_min, target]
    instead of only "the latest pause at or before target" (see
    chunker._find_break) — passed through from the slot's
    sub_chunk_window_min so pieces land on a real sentence/clause boundary
    within the range instead of an arbitrarily early one.

    `with_tiers=True` returns (piece, boundary_after) tuples instead —
    boundary_after names the splice that FOLLOWS the piece: paragraph,
    sentence, clause, word, forced, latin, or end. Piece texts are identical
    either way; punctuation stays inside the F5 request that precedes it."""
    pieces: list[tuple[str, str]] = []
    remaining = text.strip()
    while len(remaining) > target:
        cut, boundary = _find_break(remaining, target, window_min=window_min, with_tier=True)
        pieces.append((remaining[:cut].strip(), boundary))
        remaining = remaining[cut:].strip()
    if remaining:
        merged = f"{pieces[-1][0]} {remaining}" if pieces else remaining
        if pieces and len(remaining) < _MIN_TAIL_CHARS and len(merged) <= target:
            pieces[-1] = (merged, "end")
        else:
            pieces.append((remaining, "end"))
    elif pieces:
        pieces[-1] = (pieces[-1][0], "end")
    if split_latin_words:
        expanded: list[tuple[str, str]] = []
        for piece_text, boundary in pieces:
            parts = _split_latin_words(piece_text)
            expanded.extend((part, "latin") for part in parts[:-1])
            expanded.append((parts[-1], boundary))
        pieces = expanded
    if with_tiers:
        return pieces
    return [piece_text for piece_text, _ in pieces]


# ═══ from text_to_speech.py ═══════════════════════
_PIECE_TARGET = 120   # previously accepted F5 piece sizing (tts_slots.json: sub_chunk_target / window_min)
_PIECE_WINDOW_MIN = 70
_OMNI_PIECE_TARGET = 400   # OmniVoice takes whole paragraphs and puts its own pauses inside them
_OMNI_PIECE_WINDOW_MIN = 200
_SHORT_PIECE_CHARS = 25   # a piece this short has no context for F5's prosody (measured: "ได้เลย" failed 3/3 takes)
_MERGED_PIECE_MAX = 150   # merge ceiling; 240-char pieces were rejected by listening (earlier pipeline), the CFM clamp is ~450
# splice silence per boundary kind (ms): the earlier accepted f5_th_v2 slot, sentence/paragraph raised to the 420 ms chosen by A/B (2026-11-07)
PAUSE_TABLE_MS = {"sentence": 420, "paragraph": 420, "clause": 180, "word": 40, "latin": 50}


def language_mix(paragraphs: list[str]) -> tuple[int, int]:
    text = "\n".join(paragraphs)
    return len(_THAI_RE.findall(text)), len(_LATIN_RE.findall(text))


def is_english(text: str) -> bool:
    """More Latin letters than Thai characters: an English paragraph/piece (digits and symbols do not count)."""
    thai, latin = language_mix([text])
    return latin > thai


def pause_for(boundary: str) -> int:
    return PAUSE_TABLE_MS.get(boundary, PAUSE_TABLE_MS["word"])


def merge_short_pieces(rows: list[list[str]]) -> list[list[str]]:
    """Fold pieces below _SHORT_PIECE_CHARS into a neighbour of the same paragraph; the merged piece keeps the boundary of its last constituent."""
    out: list[list[str]] = []
    for text, boundary in rows:
        if out and len(text.replace(" ", "")) < _SHORT_PIECE_CHARS and len(out[-1][0]) + 1 + len(text) <= _MERGED_PIECE_MAX:
            out[-1] = [f"{out[-1][0]} {text}", boundary]
        else:
            out.append([text, boundary])
    if len(out) > 1 and len(out[0][0].replace(" ", "")) < _SHORT_PIECE_CHARS and len(out[0][0]) + 1 + len(out[1][0]) <= _MERGED_PIECE_MAX:
        out[0:2] = [[f"{out[0][0]} {out[1][0]}", out[1][1]]]
    return out


def prepare_f5(paragraphs: list[str], glossary: dict[str, str] | None = None) -> tuple[list[str], dict]:
    """F5 reads Thai only: fixed glossary, then letter-by-letter acronyms (no model call).  Whatever Latin is left is counted in stats."""
    stats = {"glossary": 0, "acronyms": 0, "terms": 0}
    spoken = []
    for paragraph in paragraphs:
        text, hits = apply_glossary(paragraph, glossary)
        stats["glossary"] += hits
        text, hits = spell_acronyms(text)
        stats["acronyms"] += hits
        spoken.append(text)
    stats["terms"] = len(find_unknown_terms(spoken))
    return spoken, stats


def plan_pieces(paragraphs: list[str], engine: str, glossary: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    """Paragraphs -> [{"text", "boundary", "language"}] ready for a voice, plus prep stats.

    OmniVoice (user decision 2026-11-15): English words stay as written and an English piece is flagged language="English";
    Thai pieces get the repeated word for "ๆ" (it misreads the mark, 2026-11-16) and Thai number words (it misreads digits:
    CER 10.1% -> 3.6%).  F5: glossary + acronyms, raw digits (A/B); "ๆ" untouched until F5 is shown to misread it."""
    omni = engine == "omnivoice"
    if omni:
        spoken, stats = list(paragraphs), {"direct_english": True, "mai_yamok": 0, "numbers": 0}
        for i, text in enumerate(spoken):
            if is_english(text):
                continue
            text, n = expand_mai_yamok(text)
            stats["mai_yamok"] += n
            text, n = expand_numbers(text)
            stats["numbers"] += n
            spoken[i] = text
    else:
        spoken, stats = prepare_f5(paragraphs, glossary)
    pieces: list[dict] = []
    for paragraph in spoken:
        rows = _split_for_tts(paragraph, _OMNI_PIECE_TARGET if omni else _PIECE_TARGET, not omni,
                              window_min=_OMNI_PIECE_WINDOW_MIN if omni else _PIECE_WINDOW_MIN, with_tiers=True)
        rows = merge_short_pieces([[t, b] for t, b in rows if t.strip()])
        if rows:
            rows[-1][1] = "paragraph"
        pieces.extend({"text": t, "boundary": b, "language": "English" if omni and is_english(t) else None} for t, b in rows)
    return pieces, stats
