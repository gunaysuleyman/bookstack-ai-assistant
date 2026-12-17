"""Language choice for the few deterministic texts the service writes itself.

Model answers follow the language of the user's latest message by instruction. Only fixed fallback texts (nothing
found, search unavailable) need a local choice: Turkish when the message is clearly Turkish, English otherwise.
German ü/ö or French ç alone do not make a message Turkish.
"""
import re
import unicodedata

_TURKISH_LETTERS = re.compile(r"[ğışĞİŞ]")
_WORD = re.compile(r"\w+", re.UNICODE)

_TURKISH_WORDS = frozenset(
    """
    acaba bana benim bir bu bunu daha değil degil diye gibi hangi hangisi için icin ile kim kime kimi kimin kiminle
    kimle lütfen lutfen merhaba mı mü neden nedir nerede nereden nasıl nasil niye olarak siz şu ve veya var yok
    yardım yardim teşekkürler tesekkurler
    """.split()
)
_ENGLISH_WORDS = frozenset(
    """
    a about am an and are can could do does for from have how i in is it me my of on please should the their this
    to was we what when where which who why will with would you your
    """.split()
)

TEXTS = {
    "missing": {
        "en": "I could not find enough documentation you can access for this question.",
        "tr": "Bu soru için erişebildiğiniz belgelerde yeterli bilgi bulamadım.",
    },
    "search_unavailable": {
        "en": "I couldn't complete the search right now. Please try again.",
        "tr": "Aramayı şu anda tamamlayamadım. Lütfen tekrar deneyin.",
    },
}


def _plain(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).replace("ı", "i")


# Turkish typed without Turkish letters ("nasil", "icin"); short words like "mi" are too ambiguous for this.
_TURKISH_PLAIN = frozenset(_plain(word) for word in _TURKISH_WORDS if len(word) >= 4)


def detect_language(text: str) -> str:
    """'tr' for a clearly Turkish message, otherwise 'en'."""
    if _TURKISH_LETTERS.search(text or ""):
        return "tr"
    words = [word.casefold() for word in _WORD.findall(text or "")]
    turkish = sum(1 for word in words if word in _TURKISH_WORDS or _plain(word) in _TURKISH_PLAIN)
    english = sum(1 for word in words if word in _ENGLISH_WORDS)
    return "tr" if turkish > english else "en"


def fixed_text(key: str, user_text: str) -> str:
    texts = TEXTS[key]
    return texts.get(detect_language(user_text), texts["en"])
