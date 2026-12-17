"""Lexical query terms for the SQLite FTS5 channels.

The FTS tables use ``unicode61 remove_diacritics 2``: it lowercases, removes diacritics (ç->c, ş->s, ğ->g, ö->o,
ü->u, İ->i, I->i) but keeps the Turkish dotless ``ı``. Terms are folded the same way here, so stopword checks and
suffix stripping see what the index sees. Natural questions are full of question framing ("who should I...",
"kiminle ... geçebilirim") and inflections ("bilgisayarım", "contacts"); those are removed or reduced to a stem that
is searched as a prefix.
"""
import re
import unicodedata
from typing import List

_TOKEN = re.compile(r"\w+", re.UNICODE)
MAX_TERMS = 24
PREFIX_MIN_CHARS = 5
STEM_MIN_CHARS = 4

# Small, conservative lists. Content words (contact, iletişim, support, ...) are never listed.
_ENGLISH_STOPWORDS = """
a about above after again all am an and any are as at be because been before being below between both but by can
could did do does doing down during each few for from further had has have having he her here hers him his how i if
in into is it its itself just me more most my myself no nor not now of off on once only or other our ours out over
own please same she should so some such than that the their theirs them then there these they this those through
to too under until up very was we were what when where which while who whom whose why will with would you your
yours yourself hi hello thanks thank
"""
_TURKISH_STOPWORDS = """
acaba ama ancak bana bazı belki ben beni benim bir biraz biri birkaç biz bize bizim bu buna bunu bunun çok da daha
de değil diye en gibi hangi hangisi hem hep her hiç için ile ise kim kime kimi kimin kiminle kimle ki mi mı mu mü
nasıl ne neden nerede nereden nereye niçin niye o ona onu onun sen sana seni senin siz size sizin şu şuna şunu
ve veya ya yani merhaba lütfen teşekkürler
"""


def fold_term(text: str) -> str:
    """Fold like unicode61 remove_diacritics 2 (dotless ı kept)."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return stripped.casefold()


STOPWORDS = frozenset(fold_term(word) for word in (_ENGLISH_STOPWORDS + _TURKISH_STOPWORDS).split())
STOPWORDS = STOPWORDS | frozenset(word.replace("ı", "i") for word in STOPWORDS)

# Inflectional endings (folded form), longest first. Turkish plural/possessive/case and English plural/verb forms.
_SUFFIXES = sorted(
    {
        # Turkish
        "larimiz", "lerimiz", "larınız", "leriniz", "larımız", "larindan", "lerinden", "larından",
        "lari", "leri", "ları", "lar", "ler", "imiz", "ımız", "umuz", "iniz", "ınız", "unuz",
        "inden", "ından", "undan", "unden", "nden", "ndan",
        "dan", "den", "tan", "ten", "nin", "nın", "nun", "yla", "yle", "la", "le",
        "da", "de", "ta", "te", "ya", "ye", "yi", "yı", "yu", "in", "ın", "un", "im", "ım", "um",
        "si", "sı", "su", "i", "ı", "u", "a", "e",
        # English
        "ies", "es", "s", "ing", "ed",
    },
    key=len,
    reverse=True,
)


def _stem(term: str) -> str:
    if term.isdigit():
        return term
    for suffix in _SUFFIXES:
        if term.endswith(suffix):
            stem = term[: -len(suffix)]
            minimum = STEM_MIN_CHARS + (1 if len(suffix) == 1 else 0)
            if len(stem) >= minimum:
                return stem
    return term


def query_terms(text: str) -> List[str]:
    """FTS5 terms: stopwords dropped, long words stemmed and searched as prefixes."""
    tokens = [token for token in _TOKEN.findall(text or "") if len(token) >= 2 and token != "_" * len(token)]
    folded = [fold_term(token) for token in tokens]
    content = [term for term in folded if term not in STOPWORDS and term.replace("ı", "i") not in STOPWORDS]
    if not content:
        content = folded
    terms: List[str] = []
    for term in content:
        prefix = len(term) >= PREFIX_MIN_CHARS and not term.isdigit()
        base = _stem(term) if prefix else term
        # The index keeps ı but an uppercase I folds to i: search both spellings.
        for variant in dict.fromkeys((base, base.replace("ı", "i"))):
            quoted = '"' + variant.replace('"', "") + '"' + ("*" if prefix else "")
            if quoted not in terms:
                terms.append(quoted)
        if len(terms) >= MAX_TERMS:
            break
    return terms[:MAX_TERMS]


def fts_match(text: str) -> str:
    return " OR ".join(query_terms(text))
