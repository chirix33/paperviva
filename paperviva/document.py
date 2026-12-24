"""Opens a PDF, or a text that alphaXiv made from one, and keeps its plain text (spec 4.1 S0, 4.3). No model is called.

The stored text is paragraphs with a blank line between them. The pages mark a quotation with text.indexOf(quote), so find()
always returns words exactly as they stand in that text, never as somebody typed them.
"""
from __future__ import annotations

import ast
import ctypes
import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path
from typing import Optional

import pypdfium2 as pdfium

FRONT = 4                                                 # pages at the start where the names of the authors can stand
ABOVE = dict(zip("´`ˆ˜¨ˇ˘˙˚˝¯", "\u0301\u0300\u0302\u0303\u0308\u030c\u0306\u0307\u030a\u030b\u0304"))      # accents that some PDFs draw beside their letter
BELOW = {"¸": "\u0327", "˛": "\u0328", ".": "\u0323", ",": "\u0326"}
CORK = "ĂĄĆČĎĚĘĞĹĽŁŃŇŊŐŔŘŚŠŞŤŢŰŮŸŹŽŻĲİđ§ăąćčďěęğĺľłńňŋőŕřśšşťţűůÿźžż"      # the letters 128 to 188 of older TeX fonts, which do not say what they are
CUT = "\x02"                                              # pdfium puts this where a word was split at a line end
LIGATURES = {chr(c): unicodedata.normalize("NFKC", chr(c)) for c in range(0xFB00, 0xFB07)}
SAME = str.maketrans({**dict.fromkeys("‐‑‒–—―−", "-"), **dict.fromkeys("‘’‚‛′`´", "'"), **dict.fromkeys("“”„‟″«»", '"')})
NUMBERED = re.compile(r"(?:(\d{1,2})((?:\.\d{1,2})*)\.?|([IVX]{1,5})\.|([A-Z](?:\.\d{1,2})*)\.?)\s+(?=[A-Z])")
NUMBER = re.compile(r"[-−–+±(\[<>=~≈]*\d[\d.,:%/)\]*†‡±x×–−-]*|[-–—]")
KNOWN = (r"abstract|summary|introduction|background|related work|literature review|theory|data|(?:materials? and )?methods?(?: and materials?)?"
         r"|methodology|experiments?|evaluation|experimental setup|results?(?: and discussion)?|findings|(?:general )?discussion|limitations"
         r"|threats to validity|conclusions?|concluding remarks|(?:discussion|summary) and (?:conclusions?|outlook)"
         r"|conclusions? and .{3,40}|acknowledge?ments?|references|bibliography|literature cited|works cited|online methods|star methods")
BACK = r"acknowledge?ments?|(?:data|code)(?: and code)? availability.*|author contributions?.*|competing interests?.*|conflicts? of interest.*|funding.*|declarations?.*|ethic.*|supplementary.*"
EMAIL = re.compile(r"(?:\{[^{}@]{1,300}\}|[\w.+-]+)\s?@\s?[A-Za-z\d-]+(?:\.[A-Za-z\d-]+)+(?:,[^\S\n]*(?=\S*@|\{|\n))?")
REFERENCES = r"references|bibliography|literature cited|works cited|references and notes"


class CannotRead(Exception):
    """The file cannot be used. The message is written for the person who chose it."""


@dataclass
class Document:
    pages: list[str]                                      # tidied text of each page, paragraphs separated by a blank line
    headings: list[tuple[int, str]] = field(default_factory=list)       # (place in text, words), in order
    paged: bool = True                                    # False: we could not tell where the pages begin, so no page number is ever given

    def __post_init__(self):
        self.text = "\n\n".join(p for p in self.pages if p)
        self.starts, at = [], 0                           # where each page starts in text; an empty page starts where the next does
        for p in self.pages:
            self.starts.append(at)
            at += len(p) + 2 if p else 0
        self._plain, self._from = _plain(self.text)
        self.numbers = numbers(self.text)
        self.references = self._references()
        self.main_end = min([a for a, _ in self.references] + [a for a, h in self.headings if a > len(self.text) * 0.3 and
                            re.match(r"(?i)(?:supplementary |online )?appendi(?:x|ces)\b|supplement(?:ary|al) (?:material|information)", h)] or [len(self.text)])
        self.words = len(self.text[:self.main_end].split()) + sum(len(self.text[a:b].split()) for a, b in self._late_methods())

    def page(self, at: int) -> Optional[int]:
        return bisect_right(self.starts, at) if self.paged else None

    def find(self, quote: str) -> Optional[tuple[Optional[int], str]]:
        """The page, and the words exactly as they stand in the text. None if they are not in one paragraph."""
        at = self.locate(quote)
        return at and (self.page(at[0]), self.text[at[0]:at[1]])

    def locate(self, quote: str, within: Optional[list[tuple[int, int]]] = None) -> Optional[tuple[int, int]]:
        """Like find(), but gives the places where the quotation starts and ends. `within`: only in these stretches."""
        wanted = _plain(re.sub(r"^[\s\"'“”‘’.…,;:]+|[\s\"'“”‘’.…,;:]+$", "", quote or ""))[0]
        if len(wanted) < 2 or not any(c.isalnum() for c in wanted):
            return None
        k = self._plain.find(wanted)
        while k >= 0:
            a, b = self._from[k], self._from[k + len(wanted) - 1] + 1
            if self._whole(a, b) and (within is None or any(x <= a and b <= y for x, y in within)):
                return a, self._first_here(a, b)
            k = self._plain.find(wanted, k + 1)
        return None

    def _whole(self, a: int, b: int) -> bool:
        """"timed out on 2" is not in "timed out on 20", nor "on 2" in "on 2.5"."""
        t = self.text
        joined = lambda left, right: left.isalnum() and right.isalnum() and (left.isdigit() or not right.isdigit())
        if (a and joined(t[a - 1], t[a])) or (b < len(t) and joined(t[b - 1], t[b])):
            return False
        return not (t[b - 1].isdigit() and re.match(r"[.,]\d", t[b:b + 2]) or t[a].isdigit() and re.search(r"\d[.,]$", t[max(0, a - 2):a]))

    def _first_here(self, a: int, b: int) -> int:
        """Add words until a page that searches for the quotation lands here and not on an earlier, longer word."""
        while self.text.find(self.text[a:b]) < a:
            more = re.compile(r" ?[^\s]+").match(self.text, b)
            if not more:
                break
            b = more.end()
        return b

    def paragraph(self, at: int) -> str:
        start = self.text.rfind("\n\n", 0, at)
        end = self.text.find("\n\n", at)
        return self.text[0 if start < 0 else start + 2:len(self.text) if end < 0 else end]

    # ---------- the parts where a paper states its main claims (spec 7.3, 14) ----------

    def part(self, name: str) -> list[tuple[int, int]]:
        """Where the abstract, the list of contributions or the conclusion stands. Empty if we could not find it."""
        return {"abstract": self._abstract, "contributions": self._contributions, "conclusion": self._conclusion}[name]()

    def _heading(self, pattern: str, before: Optional[int] = None) -> Optional[tuple[int, int]]:
        """A heading with this name, and where the next heading of the same level starts."""
        found = [i for i, (a, h) in enumerate(self.headings) if re.fullmatch(f"(?i)(?:{pattern})[.:]?", _bare(h)) and (before is None or a < before)]
        if not found:
            return None
        at, words = self.headings[found[-1]]
        level = r"(?:\d{1,2}\.?|[IVX]{1,5}\.)\s" if NUMBERED.match(words) else r"(?!)"        # numbered papers: any main section
        end = next((a for a, h in self.headings[found[-1] + 1:] if re.match(level, h) or re.fullmatch(f"(?i){KNOWN}|{BACK}", _bare(h))), self.main_end)
        return at + len(words), min(end, self.main_end) if at < self.main_end else end      # never on into an appendix

    def _abstract(self) -> list[tuple[int, int]]:
        opening = len(self.text) // 4 + 3000
        intro = next((a for a, h in self.headings if re.fullmatch("(?i)introduction", _bare(h))), None)
        named = re.compile(r"(?im)^(?:abstract|summary)\b").search(self.text, 0, opening)
        if named:
            end = min([a for a, _ in self.headings if a > named.end()] + [self.main_end])
            return [(named.start(), self._after_words(named.start(), min(end, intro or end) if intro and intro > named.end() else end, 500))]
        if intro and intro < opening:
            return [(0, intro)]
        return [(0, self._after_words(0, self.main_end, max(20, min(300, self.words * 15 // 100))))]

    def _contributions(self) -> list[tuple[int, int]]:
        intro = self._heading("introduction")
        found = intro and re.compile(r"(?i)\bcontribut(?:ions?|e)\b").search(self.text, intro[0], intro[1])
        return [(found.start(), min(intro[1], found.start() + 2500))] if found else []

    def _conclusion(self) -> list[tuple[int, int]]:
        named = self._heading(r"conclusions?|concluding remarks|(?:discussion|summary) and (?:conclusions?|outlook)|conclusions? and .{3,40}")
        if named:
            return [named]
        start, end = self._heading("(?:general )?discussion") or (0, self.main_end)
        keep = max(1, min(300, self.words * 15 // 100))                    # no such heading: the closing words (spec 14)
        words = [m.start() for m in re.finditer(r"\S+", self.text[start:end])]
        if not words:
            return []
        at = start + words[-min(keep, len(words))]
        sentence = max(self.text.rfind(". ", start, at) + 2, self.text.rfind("\n\n", start, at) + 2, start)
        return [(sentence, end)]

    def _after_words(self, start: int, end: int, count: int) -> int:
        words = list(re.finditer(r"\S+", self.text[start:end]))
        return end if len(words) <= count else start + words[count - 1].end()

    def _references(self) -> list[tuple[int, int]]:
        """The list of references, only if it stands under its own heading in the later part."""
        for i, (a, h) in enumerate(self.headings):
            if a > len(self.text) * 0.3 and re.fullmatch(f"(?i){REFERENCES}", _bare(h)):
                after = r"(?i)appendi(?:x|ces)\b.*|supplement.*|(?:materials? and |online |star )?methods?"
                return [(a, next((b for b, x in self.headings[i + 1:] if re.fullmatch(after, _bare(x)) or re.fullmatch(after, x)
                                  or re.match(r"A(?:\.1)?\s+[A-Z]", x)), len(self.text)))]
        return []

    def _late_methods(self) -> list[tuple[int, int]]:
        """Some journals print the methods after the references. They belong to the main text."""
        return [(a, next((b for b, _ in self.headings if b > a and re.match(r"(?i)appendi|supplement|" + REFERENCES, _)), len(self.text)))
                for a, h in self.headings if a > self.main_end and re.fullmatch(r"(?i)(?:materials? and |online |star )?methods?", _bare(h))][:1]

    def for_model(self) -> str:
        """The paper with page marks and without the list of references."""
        out = []
        for n, (start, page) in enumerate(zip(self.starts, self.pages), 1):
            keep = page
            for a, b in self.references:
                x, y = max(a, start) - start, min(b, start + len(page)) - start
                keep = keep[:x] + keep[y:] if x < y else keep
            if keep.strip():
                out.append(f"[page {n}]\n{keep.strip()}" if self.paged else keep.strip())
        return "\n\n".join(out)


def _bare(heading: str) -> str:
    return NUMBERED.sub("", heading, count=1).strip() if NUMBERED.match(heading) else heading.strip()


def _plain(text: str) -> tuple[str, list[int]]:
    """Letters in one form, and for each of them its place in `text`. Spaces and hyphens stay only next to figures."""
    out, places = [], []
    for m in re.finditer(r"\n\n+|\s+|[^\s]", text.translate(SAME)):
        c, i, j = m[0], m.start(), m.end()
        if c[0].isspace():
            if "\n\n" in c:
                c = "\n"                                  # nothing we search for holds this, so no match crosses a paragraph
            elif i and j < len(text) and text[i - 1].isdigit() and text[j].isdigit():
                c = " "
            else:
                continue
        elif c == "\xad":
            continue
        elif c == "-":
            left, right = text[:i].rstrip()[-1:] if i and text[i - 1].isspace() else text[i - 1:i], text[j:j + 1] if j < len(text) and not text[j].isspace() else text[j:j + 9].lstrip()[:1]
            if left.isalpha() and right.isalpha():
                continue
        for x in LIGATURES.get(c, c).lower():
            out.append(x)
            places.append(i)
    return "".join(out), places


# ---------- numbers and symbols ----------

PRINTED = re.compile(r"(?<![A-Za-z\d.])(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|(?<![\w.])\.\d+")
WORDS = {w: float(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def numbers(text: str, words: bool = False) -> set[float]:
    """Every number that a text prints. `words`: also "two" and the like."""
    found = {float(x.replace(",", "")) for x in PRINTED.findall(text)} | {WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if words and w in WORDS}
    return found | {float(x.replace(" ", "")) for x in re.findall(r"(?<![\d.])\d{1,3}(?: \d{3})+(?![\d.])", text)}


def figure(x: float) -> str:
    return f"{x:,.1f}".removesuffix(".0") if abs(x) >= 10 else f"{x:.3g}"


def calculate(expression: str) -> tuple[float, set[float]]:
    """The value, and the numbers used. Only numbers, + - * / and brackets: anything else is a ValueError, and nothing is ever run."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(expression)).translate(str.maketrans("×÷−–", "*/--")).strip()
    if len(text) > 300 or not re.fullmatch(r"[\d.+\-*/() ]+", text) or "**" in text or "//" in text:
        raise ValueError(f"{expression!r} may hold only numbers, + - * / and brackets")
    used: set[float] = set()

    def value(n) -> float:
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            used.add(float(n.value))
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -value(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            a, b = value(n.left), value(n.right)
            return a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b if isinstance(n.op, ast.Mult) else a / b
        raise ValueError(f"{expression!r} is not simple arithmetic")
    try:
        return value(ast.parse(text, mode="eval").body), used
    except (SyntaxError, ZeroDivisionError, RecursionError, OverflowError) as e:
        raise ValueError(f"{expression!r} cannot be worked out ({type(e).__name__})") from None


def has_symbols(quote: str) -> bool:
    """Formulas, which PDF text can garble without warning (4.4). A plain result such as "p < 0.05" or "2 x 2" is not one."""
    rest = re.sub(r"[^\W\d_][\w²]{0,14}\s*(?:\([\d., ]+\))?\s*[=<>≤≥≈]\s*[-−+]?[\d.][\d.,]*|\d\s*[×±]\s*\d|[≥≤<>≈~±]\s*[-−]?[\d.]+", " ", quote)
    return bool(re.search(r"[=<>≤≥≠≈≡∝±×÷√∑∏∫∂∇∞∈∉⊂⊆∪∩∀∃→⇒↦∥∘◦‖^\ue000-\uf8ff\ufffd]|(?<!\w)[α-ωΑ-Ω](?!\w)|[\U0001d400-\U0001d7ff]", rest))


# ---------- from the file to tidy pages ----------

def read_pdf(source) -> Document:
    """`source`: where the file is, or its content."""
    if not isinstance(source, bytes) and not Path(source).is_file():
        raise CannotRead(f"There is no file at {source}.")
    try:
        pdf = pdfium.PdfDocument(source if isinstance(source, bytes) else Path(source).read_bytes())
    except pdfium.PdfiumError as e:
        if "password" in str(e).lower() or "security" in str(e).lower():
            raise CannotRead("This PDF is locked with a password. Save a copy without the password and try again.") from None
        raise CannotRead("This file is damaged or is not a PDF, so it cannot be opened.") from None
    try:
        pages = [pdf[i].get_textpage() for i in range(len(pdf))]
        raw = [_accents_inside(_with_accents(p, p.get_text_bounded())) if i < FRONT else p.get_text_bounded() for i, p in enumerate(pages)]
    except pdfium.PdfiumError:
        raise CannotRead("A page of this PDF is damaged, so the text cannot be read.") from None
    finally:
        pdf.close()
    if (count := _words(raw)) < 20 or count < 15 * len(raw):
        raise CannotRead("This PDF has no text that a computer can read. It is probably a scan. Run text recognition (OCR) on it first.")
    return tidy(raw)


def _together(letter: str, accents: list[str]) -> str:
    """One letter with its accents, or nothing if there is no such letter. The circumflex and the breve come first: "ế"."""
    marks = sorted(((ABOVE | BELOW)[a] for a in accents), key=lambda m: m not in "\u0302\u0306")
    one = unicodedata.normalize("NFC", {"ı": "i", "ȷ": "j"}.get(letter, letter) + "".join(marks))
    return one if len(one) == 1 else ""


def _raised(page, i: int) -> bool:
    """A smaller letter that stands higher than the one before it: the mark of an affiliation or a footnote."""
    raw, x, y, before = pdfium.raw, ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    large, small = raw.FPDFText_GetFontSize(page, i - 1), raw.FPDFText_GetFontSize(page, i)
    return bool(small < .85 * large and raw.FPDFText_GetCharOrigin(page, i - 1, x, before) and raw.FPDFText_GetCharOrigin(page, i, x, y)
                and .15 * large < y.value - before.value < large)


def _over(page, i: int) -> bool:
    """Something is drawn here, and it lies on the next letter. A real space has no height."""
    (l, b, r, t), (L, B, R, T) = page.get_charbox(i), page.get_charbox(i + 1)
    return t > b and L - .3 * (T - B) <= l and r <= R + .3 * (T - B) and B < b and t < T


def _with_accents(page, text: str) -> str:
    """Many PDFs draw an accent as a sign of its own, and the text then says "Moller ¨". Where it stands on the page shows which letter it belongs to: "Möller"."""
    signs = [chr(pdfium.raw.FPDFText_GetUnicode(page, i)) for i in range(page.count_chars())]
    if any("\x80" <= s <= "\xbc" and pdfium.raw.FPDFText_HasUnicodeMapError(page, i) == 1 for i, s in enumerate(signs)):
        real = lambda s: re.sub("[\x80-\x9f]|(?<=[^\\W\\d_])[\xa0-\xbc](?=[^\\W\\d_])", lambda m: CORK[ord(m[0]) - 128], s)
        text, signs = real(text), list(real("".join(signs)))
    marks: dict[int, list[int]] = {}
    for i, sign in enumerate(signs):
        if sign not in ABOVE and sign not in BELOW:
            continue
        best, (left, bottom, right, top) = None, page.get_charbox(i)
        for j in range(max(0, i - 6), i) if sign in ".," else range(max(0, i - 200), min(len(signs), i + 201)):      # a point under a letter comes right after it
            if not signs[j].isalpha() or signs[j] in ABOVE or sign == "," and signs[j] not in "sStT":
                continue
            l, b, r, t = page.get_charbox(j)
            middle, gap, high = (left + right) / 2, bottom - t if sign in ABOVE else b - top, t - b
            if l <= middle <= r and (0 if sign in ".," else -.4 * high) <= gap <= high and (not best or abs(middle - (l + r) / 2) < best[0]):
                best = abs(middle - (l + r) / 2), j
        if best:
            marks.setdefault(best[1], []).append(i)
    raised = [i for i in range(2, len(signs)) if signs[i].isalpha() and signs[i - 1].isalpha() and signs[i - 2].isalpha() and _raised(page, i)]
    strokes = [i + 1 for i, s in enumerate(signs[:-1]) if s == " " and signs[i + 1] in "lL" and pdfium.raw.FPDFText_HasUnicodeMapError(page, i) == 1 and _over(page, i)]
    if not marks and not raised and not strokes:
        return text
    at, k = {}, 0                                         # where each sign stands in `text`, which has other spaces
    for i, sign in enumerate(signs):
        if sign.isspace() or not sign.isprintable():
            continue
        while k < len(text) and (text[k].isspace() or not text[k].isprintable()):
            k += 1
        if text[k:k + 1] == sign:
            at[i], k = k, k + 1
    out, whole = list(text), []
    for i in raised:                                      # "Noor Example" with a small a above the line is not "Noor Examplea"
        if i in at:
            out[at[i]] = " " + out[at[i]]
    for j in strokes:                                     # "Kiko la": older TeX fonts keep the stroke of "ł" where others have the space
        if j in at:
            out[at[j]] = {"l": "ł", "L": "Ł"}[signs[j]]
            whole.append(j)
    for j, own in marks.items():
        one = _together(signs[j], [signs[i] for i in own])
        if one and j in at and all(i in at for i in own):
            out[at[j]] = one
            whole.append(j)
            for i in own:
                out[at[i]] = ""
    loose = {i for own in marks.values() for i in own}
    for j in whole:                                       # "GONÇ ALVES": the loose accent made it look like two words
        l, b, r, t = page.get_charbox(j)
        for side in (range(j + 1, len(signs)), range(j - 1, -1, -1)):
            k = next((k for k in side if k in at and k not in loose), None)
            if k is not None and signs[k].isalpha():
                L, B, R, T = page.get_charbox(k)
                if max(L - r, l - R) < .2 * (t - b) and min(t, T) > max(b, B):
                    a, z = sorted((at[j], at[k]))
                    out[a + 1:z] = ["" if c.isspace() else c for c in out[a + 1:z]]
    return "".join(out)


def _words(raw: list[str]) -> int:
    return sum(len(re.findall(r"[^\W\d_]{2,}", t)) for t in raw)


def read_text(raw: bytes) -> Document:
    """The paper's own text as alphaXiv sends it."""
    text = raw.decode("utf-8", "replace")
    pages, sure = _split_pages(text)
    marks = re.findall(r"(?m)^#{1,4} \S", text[:3000])    # at the start only: a paper about language models can print a prompt with such marks
    if not sure and (len(marks) >= 3 or re.match(r"\s*#{1,4} \S", text)):                 # a summary has no printed page numbers
        raise CannotRead("What alphaXiv sent looks like a summary of this paper and not like its own words, so we cannot use it. Please add the PDF instead.")
    if _words(pages) < 100:
        raise CannotRead("alphaXiv did not send the text of this paper. Please try again later, or add the PDF instead.")
    document = tidy([_accents_inside(p) if i < FRONT else p for i, p in enumerate(pages)])
    document.paged = sure
    return document


def _accents_inside(text: str) -> str:
    """alphaXiv, and some PDFs, have such an accent directly before its letter: "Koji´c"."""
    for _ in range(2):                                    # Vietnamese letters can have two
        text = re.sub(r"((?<=[^\W\d_])`|[´ˆ˜¨ˇ˘˙˚˝¯¸˛])([^\W\d_ˆˇ])", lambda m: _together(m[2], [m[1]]) or m[0], text)
    return text


def _split_pages(text: str) -> tuple[list[str], bool]:
    """alphaXiv puts one blank line between two pages. It does not promise this, and a formula can hold a blank line too, so the
    number printed at the end of a page decides. False: the numbers do not settle it, and the pages are only our best guess."""
    out, waiting, unclear = [], [], False
    parts = re.split(r"\r?\n\r?\n", text.strip("\r\n"))
    if _numbered_lines(parts):
        return parts, True
    for part in parts:
        waiting.append(part)
        last = part.strip().split("\n")[-1].strip()
        printed = int(last) - len(out) if re.fullmatch(r"\d{1,4}", last) else -1       # how many pages end here, says the paper
        unclear |= printed == 0 and bool(out)               # the same page number again: a formula ended in it, or a supplement counts from 1 again
        if printed == len(waiting):
            out, waiting = out + waiting, []
        elif printed == 1:
            unclear |= len(out) < 2                       # if page 1 prints no number, a formula that ends in 1 looks just like it
            out, waiting = [*out, "\n".join(waiting)], []
    return out + waiting, bool(out) and not unclear and not waiting and all(len(p.split()) < 3000 for p in out + waiting)


def _numbered_lines(parts: list[str]) -> bool:
    """A review copy: every page begins with the numbers of its lines (000 to 054), and the next page counts on (055 to 109). A piece that is not a page cannot do that."""
    following = None
    for part in parts:
        numbers = [int(line) for line in takewhile(re.compile(r"\d{1,4}").fullmatch, (line.strip() for line in part.strip().split("\n")))]
        if len(numbers) < 20 or numbers != list(range(numbers[0], numbers[0] + len(numbers))) or (numbers[0] > 1 if following is None else numbers[0] != following):
            return False
        following = numbers[-1] + 1
    return len(parts) > 1


def tidy(raw: list[str]) -> Document:
    """Page texts as they come out of the PDF, made into a Document."""
    raw = [EMAIL.sub("", p) for p in raw]                 # nobody needs them, and the text goes to an AI service
    split = _without_line_numbers([_lines(p) for p in raw])
    pages = [_without_edges(p, repeated) for repeated in [_repeated_edges(split)] for p in split]
    whole = re.sub(rf"[^\W\d_]+[{CUT}-] [^\W\d_]+", " ", " ".join(" ".join(p) for p in pages))      # halves of split words are not words
    words = Counter(re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", whole.lower()))
    texts, headings, at = [], [], 0
    for lines in pages:
        paragraphs = _paragraphs(lines, words)
        for text, is_heading in paragraphs:
            if is_heading:
                headings.append((at, text))
            at += len(text) + 2
        texts.append("\n\n".join(t for t, _ in paragraphs))
    return Document(texts, headings)


def _lines(page: str) -> list[str]:
    page = page.replace(CUT, CUT + "\n").replace("\xad", "").replace("\r\n", "\n").replace("\r", "\n")
    page = "".join(LIGATURES.get(c, c) for c in page if c in "\n" + CUT or not unicodedata.category(c) in ("Cc", "Cf"))
    page = re.sub(r"([¨´])([A-Za-z])", lambda m: unicodedata.normalize("NFC", m[2] + {"¨": "\u0308", "´": "\u0301"}[m[1]]), page)      # an accent that stands before its letter
    return [line for x in page.split("\n") if (line := re.sub(r"[^\S\n]+", " ", x).strip())]


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line)


def _without_line_numbers(pages: list[list[str]]) -> list[list[str]]:
    """Review copies print a number beside every line. They come out as lines of their own that count up: 1, 2, 3, on into the next page."""
    out, last = [], None                                  # the last line number on the pages before
    for lines in pages:
        runs, drop = [], set()
        for i in (i for i, x in enumerate(lines) if re.fullmatch(r"\d{1,5}", x)):
            if runs and int(lines[i]) == int(lines[runs[-1][-1]]) + 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        for run in runs:
            if len(run) >= 20 or len(run) > 1 and last is not None and int(lines[run[0]]) == last + 1:      # a short last page goes on counting
                drop.update(run)
                last = int(lines[run[-1]])
        out.append([x for i, x in enumerate(lines) if i not in drop])
    return out


def _repeated_edges(pages: list[list[str]]) -> set[str]:
    """Running headers, footers and page numbers: the same line, apart from figures, at the edge of many pages."""
    seen = Counter(s for lines in pages for s in {_shape(x) for x in lines[:2] + lines[-2:]})
    return {s for s, n in seen.items() if n >= max(3, len(pages) * 0.3)}


def _without_edges(lines: list[str], repeated: set[str]) -> list[str]:
    edge = lambda x: _shape(x) in repeated or re.match(r"arXiv:\d{4}\.\d+", x)
    for _ in range(2):
        lines = lines[1:] if lines and edge(lines[0]) else lines
        lines = lines[:-1] if lines and edge(lines[-1]) else lines
    return lines


def _tabular(line: str) -> bool:
    tokens = line.split()
    return len(tokens) >= 3 and sum(bool(NUMBER.fullmatch(t)) for t in tokens) >= len(tokens) * 0.5


def _is_heading(line: str, before: str, after: str) -> bool:
    bare = _bare(line)
    if re.fullmatch(f"(?i){KNOWN}|{BACK}|{REFERENCES}|appendi(?:x|ces)", bare) and line[0].isupper() | line[0].isdigit() and len(line) < 70:
        return not before or before[-1] not in ",;-"
    ended = not before or before[-1] in ".?!:)" or _bare(before) != before or bool(re.fullmatch(f"(?i){KNOWN}", before))
    if not ended or line[-1] in ".,;:-" + CUT or _tabular(line) or len(line.split()) > 14 or len(line) > 100:
        return False
    if sum(c.isalpha() or c.isspace() for c in bare) < 0.85 * len(bare):
        return False
    if re.match(r"\d{1,2}\. .*(?:,| is | are )", line):
        return False
    if bare != line:                                      # a numbered list item runs on in small letters; a heading does not
        return not after[:1].islower() and not re.search(r"\b(?:a|an|and|by|for|from|in|of|on|or|that|the|to|we|with)$", line)
    return line[0].isupper() and len(line) < 0.75 * len(after) and after[:1].isupper() and len(line.split()) > 1 and len(line) > 8


def _paragraphs(lines: list[str], words: Counter) -> list[tuple[str, bool]]:
    """Lines joined into paragraphs. A PDF does not mark them, so a short line that ends a sentence ends the paragraph."""
    out: list[tuple[str, bool]] = []
    now: list[str] = []

    def close():
        if now:
            out.append((_join(now, words), False))
            now.clear()
    for i, line in enumerate(lines):
        before, after = lines[i - 1] if i else "", lines[i + 1] if i + 1 < len(lines) else ""
        if _is_heading(line, before, after):
            close()
            out.append((line.replace(CUT, ""), True))
            continue
        small = lambda s: len(re.findall(r"\b[a-z]{2,}\b", s))
        prose = now and small(line) > 1 and small(now[-1]) > 4 and not re.search(r"[.?!:]$", now[-1]) and not _tabular(after)       # a sentence full of numbers
        if _tabular(line) and not prose and not (now and now[-1].endswith(CUT)):
            close()
            out.append((line.replace(CUT, "-"), False))
            continue
        now.append(line)
        usual = max(map(len, now[-4:-1] or [after]))
        if re.search(r"[.?!:][\"”’)\]]?$", line) and len(line) < 0.8 * usual:
            close()
    close()
    return out


def _join(lines: list[str], words: Counter) -> str:
    text = lines[0]
    for line in lines[1:]:
        if text[-1] == CUT or re.search(r"\w-$", text):
            left, right = re.search(r"([^\W\d_]*).$", text)[1].lower(), re.match(r"[^\W\d_]*", line)[0].lower()
            whole, both = words[left + right], words[f"{left}-{right}"]
            keep = not left or not line[0].islower() or (both > whole if both or whole else min(len(left), len(right)) > 3 and words[left] and words[right])
            text = text[:-1] + ("-" if keep else "") + line
        else:
            text += " " + line
    return text.replace(CUT, "-")
