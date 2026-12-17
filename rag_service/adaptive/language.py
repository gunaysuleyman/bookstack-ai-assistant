"""Language choice for the few deterministic texts the service writes itself.

Model answers follow the language of the user's latest message by instruction. Only fixed fallback texts (nothing
found, search unavailable, greeting fallback) need a local choice: Turkish when the message is clearly Turkish,
English otherwise. German ü/ö or French ç alone do not make a message Turkish.

A message that is only a greeting or thanks ("hi", "merhaba", "danke") is answered without a model call; the word
itself names the language, so the reply is in the user's language for every language listed in ``_SMALL_TALK``.
"""
import re
import unicodedata

_TURKISH_LETTERS = re.compile(r"[ğışĞİŞ]")
_WORD = re.compile(r"\w+", re.UNICODE)

_TURKISH_WORDS = frozenset(
    """
    acaba bana benim bir bu bunu daha değil degil diye gibi hangi hangisi için icin ile kim kime kimi kimin kiminle
    kimle lütfen lutfen merhaba mı mü neden nedir nerede nereden nasıl nasil niye olarak siz şu ve veya var yok
    yardım yardim teşekkürler tesekkurler nasılsın nasilsin kaç kac sayfa sayfalar sayfada sayfayı kitap kitaplar
    kitaplık raf raflar selam selamlar lazım lazim diyor
    """.split()
)
# Turkish words that are also common in other languages (French "ne", Italian "mi"): they only add weight to a
# message that already has a clear Turkish signal.
_WEAK_TURKISH_WORDS = frozenset("ne mi mu".split())
# Function words of other languages the service often sees; they count against a Turkish guess.
_OTHER_WORDS = frozenset(
    """
    le la les de des du je tu il elle pas est et une un non che di della per sono el los las del que por es und
    der die das ist nicht ich wie wo was ein eine
    """.split()
)
# Turkish verb endings typed without Turkish letters: "yapabilirsin", "diyor", "bilir misin".
_TURKISH_SUFFIX = re.compile(r"[ae]bil(?:ir|ecek|iyor)|\w[iu]yor(?:um|sun|uz|lar)?$|^m[iu]s[iu]n(?:iz)?$")
_ENGLISH_WORDS = frozenset(
    """
    a about am an and are can could do does for from have how i in is it me my of on please should the their this
    to was we what when where which who why will with would you your
    """.split()
)

_CAPABILITIES_WITH_IMAGES = {
    "en": "Hello! I can search the documentation you have access to and answer your questions about it, including "
          "what its images and screenshots show. I can also tell you which books and shelves you can see. "
          "What would you like to know?",
    "tr": "Merhaba! Erişiminiz olan belgelerde arama yapıp sorularınızı yanıtlayabilirim; belgelerdeki görsellerde "
          "ve ekran görüntülerinde gösterilenler de buna dahil. Görebildiğiniz kitapları ve rafları da "
          "söyleyebilirim. Ne öğrenmek istersiniz?",
    "de": "Hallo! Ich kann die Dokumentation durchsuchen, auf die Sie Zugriff haben, und Ihre Fragen dazu "
          "beantworten, auch zu dem, was Bilder und Screenshots darin zeigen. Außerdem kann ich Ihnen sagen, "
          "welche Bücher und Regale Sie sehen können. Was möchten Sie wissen?",
    "fr": "Bonjour ! Je peux rechercher dans la documentation à laquelle vous avez accès et répondre à vos "
          "questions, y compris sur ce que montrent ses images et captures d'écran. Je peux aussi vous indiquer "
          "les livres et les étagères que vous pouvez consulter. Que souhaitez-vous savoir ?",
    "es": "¡Hola! Puedo buscar en la documentación a la que tiene acceso y responder a sus preguntas sobre ella, "
          "incluido lo que muestran sus imágenes y capturas de pantalla. También puedo indicarle qué libros y "
          "estanterías puede ver. ¿Qué le gustaría saber?",
    "it": "Ciao! Posso cercare nella documentazione a cui hai accesso e rispondere alle tue domande, anche su ciò "
          "che mostrano le immagini e gli screenshot. Posso anche dirti quali libri e scaffali puoi vedere. "
          "Cosa vorresti sapere?",
}

# Without the visual index the assistant knows nothing about images, so the greeting does not promise it.
_CAPABILITIES = {
    "en": "Hello! I can search the documentation you have access to and answer your questions about it. I can also "
          "tell you which books and shelves you can see. What would you like to know?",
    "tr": "Merhaba! Erişiminiz olan belgelerde arama yapıp sorularınızı yanıtlayabilirim. Görebildiğiniz kitapları "
          "ve rafları da söyleyebilirim. Ne öğrenmek istersiniz?",
    "de": "Hallo! Ich kann die Dokumentation durchsuchen, auf die Sie Zugriff haben, und Ihre Fragen dazu "
          "beantworten. Außerdem kann ich Ihnen sagen, welche Bücher und Regale Sie sehen können. "
          "Was möchten Sie wissen?",
    "fr": "Bonjour ! Je peux rechercher dans la documentation à laquelle vous avez accès et répondre à vos "
          "questions. Je peux aussi vous indiquer les livres et les étagères que vous pouvez consulter. "
          "Que souhaitez-vous savoir ?",
    "es": "¡Hola! Puedo buscar en la documentación a la que tiene acceso y responder a sus preguntas sobre ella. "
          "También puedo indicarle qué libros y estanterías puede ver. ¿Qué le gustaría saber?",
    "it": "Ciao! Posso cercare nella documentazione a cui hai accesso e rispondere alle tue domande. Posso anche "
          "dirti quali libri e scaffali puoi vedere. Cosa vorresti sapere?",
}

TEXTS = {
    "greeting": _CAPABILITIES,
    "greeting_images": _CAPABILITIES_WITH_IMAGES,
    "thanks": {
        "en": "You're welcome! Let me know if you have another question about the documentation.",
        "tr": "Rica ederim! Belgelerle ilgili başka bir sorunuz olursa yardımcı olmaktan memnuniyet duyarım.",
        "de": "Gern geschehen! Melden Sie sich, wenn Sie noch eine Frage zur Dokumentation haben.",
        "fr": "Avec plaisir ! N'hésitez pas si vous avez une autre question sur la documentation.",
        "es": "¡De nada! Avíseme si tiene otra pregunta sobre la documentación.",
        "it": "Prego! Fammi sapere se hai un'altra domanda sulla documentazione.",
    },
    "clarify": {
        "en": "Could you tell me a little more about what you are looking for?",
        "tr": "Ne aradığınızı biraz daha açabilir misiniz?",
        "de": "Können Sie mir etwas genauer sagen, wonach Sie suchen?",
        "fr": "Pouvez-vous m'en dire un peu plus sur ce que vous cherchez ?",
        "es": "¿Podría contarme un poco más sobre lo que busca?",
        "it": "Puoi dirmi qualcosa di più su ciò che stai cercando?",
    },
    "unavailable": {
        "en": "The AI assistant is temporarily unavailable. Please try again in a moment.",
        "tr": "Yapay zekâ asistanı şu anda yanıt veremiyor. Lütfen birazdan tekrar deneyin.",
        "de": "Der KI-Assistent ist vorübergehend nicht verfügbar. Bitte versuchen Sie es gleich noch einmal.",
        "fr": "L'assistant IA est temporairement indisponible. Veuillez réessayer dans un instant.",
        "es": "El asistente de IA no está disponible en este momento. Inténtelo de nuevo en unos instantes.",
        "it": "L'assistente IA non è momentaneamente disponibile. Riprova tra poco.",
    },
    "missing": {
        "en": "I could not find enough documentation you can access for this question.",
        "tr": "Bu soru için erişebildiğiniz belgelerde yeterli bilgi bulamadım.",
        "de": "Ich habe in der Dokumentation, auf die Sie Zugriff haben, nicht genug zu dieser Frage gefunden.",
        "fr": "Je n'ai pas trouvé assez d'informations sur cette question dans la documentation à laquelle vous avez accès.",
        "es": "No encontré suficiente información sobre esta pregunta en la documentación a la que tiene acceso.",
        "it": "Non ho trovato abbastanza informazioni su questa domanda nella documentazione a cui hai accesso.",
    },
    "search_unavailable": {
        "en": "I couldn't complete the search right now. Please try again.",
        "tr": "Aramayı şu anda tamamlayamadım. Lütfen tekrar deneyin.",
        "de": "Ich konnte die Suche gerade nicht abschließen. Bitte versuchen Sie es noch einmal.",
        "fr": "Je n'ai pas pu terminer la recherche pour le moment. Veuillez réessayer.",
        "es": "No pude completar la búsqueda en este momento. Inténtelo de nuevo.",
        "it": "Non sono riuscito a completare la ricerca in questo momento. Riprova.",
    },
}

# Fixed fallback texts also exist in the greeting languages. Function words and letters pick one of them; with no
# clear signal the text is English. Model answers are unaffected: they follow the user's language by instruction.
_FALLBACK_WORDS = {
    "de": frozenset("""
        der die das den dem des und ist nicht ich wie wo was wer warum wann welche welcher welches ein eine einen
        finde finden kann können mein meine meinen für über bitte sie wir mit von zu zum zur auch oder gibt es
        habe hat sind wird werden mich mir dieser diese
    """.split()),
    "fr": frozenset("""
        le les du je tu il elle pas est et une où comment pourquoi quel quelle quels quelles pour avec dans sur mon
        ma mes vous nous ce cette qui que trouve trouver puis peux est-ce au aux
    """.split()),
    "es": frozenset("""
        el los las del que por es y una dónde donde cómo qué cuál cuáles para con en mi mis usted está están puedo
        puede encuentro hay mi sobre esta este
    """.split()),
    "it": frozenset("""
        il lo gli della delle dello del che per sono è e una dove dov come perché quale quali con nel nella mio mia
        si non posso trovo trovare questo questa sul sulla
    """.split()),
}
# Words that alone mark a short phrase ("Hilfe bitte", "Danke"): never English words, rare in other languages here.
_FALLBACK_STRONG = {
    "de": frozenset("bitte danke hilfe ich nicht und warum welche können gibt".split()),
    "fr": frozenset("merci aide pourquoi comment bonjour je".split()),
    "es": frozenset("gracias ayuda favor dónde cómo necesito".split()),
    "it": frozenset("grazie aiuto perché dove sono".split()),
}
_FALLBACK_LETTERS = {"de": re.compile(r"[äöüßÄÖÜ]"), "es": re.compile(r"[ñ¿¡Ñ]"), "fr": re.compile(r"[çœÇ]|\boù\b")}


def _plain(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).replace("ı", "i")


# Turkish typed without Turkish letters ("nasil", "icin"); short words like "mi" are too ambiguous for this.
_TURKISH_PLAIN = frozenset(_plain(word) for word in _TURKISH_WORDS if len(word) >= 4)


def detect_language(text: str) -> str:
    """'tr' for a clearly Turkish message, otherwise 'en'."""
    if _TURKISH_LETTERS.search(text or ""):
        return "tr"
    words = [word.casefold() for word in _WORD.findall(text or "")]
    turkish = sum(
        1 for word in words
        if word in _TURKISH_WORDS or _plain(word) in _TURKISH_PLAIN or _TURKISH_SUFFIX.search(_plain(word))
    )
    if not turkish:
        return "en"
    turkish += 0.5 * sum(1 for word in words if word in _WEAK_TURKISH_WORDS)
    other = sum(1 for word in words if word in _ENGLISH_WORDS or word in _OTHER_WORDS)
    return "tr" if turkish > other else "en"


def fallback_language(text: str) -> str:
    """Language of a fixed fallback text: tr, de, fr, es, it, or en when no other language is clear."""
    if detect_language(text) == "tr":
        return "tr"
    words = [word.casefold() for word in _WORD.findall(text or "")]
    english = sum(1 for word in words if word in _ENGLISH_WORDS)
    scores = {
        # A strong word counts twice, so it alone is enough; an ordinary function word needs a second signal.
        language: sum(2 if word in _FALLBACK_STRONG[language] else 1 for word in words if word in vocabulary
                      or word in _FALLBACK_STRONG[language])
        + (2 if _FALLBACK_LETTERS.get(language) and _FALLBACK_LETTERS[language].search(text or "") else 0)
        for language, vocabulary in _FALLBACK_WORDS.items()
    }
    best = max(scores, key=lambda language: scores[language])
    ranked = sorted(scores.values(), reverse=True)
    if ranked[0] >= 2 and ranked[0] > english and ranked[0] > ranked[1]:
        return best
    return "en"


def fixed_text(key: str, user_text: str) -> str:
    texts = TEXTS[key]
    return texts.get(fallback_language(user_text), texts["en"])


# Whole-message greetings and thanks, compared without accents, case or punctuation.
_SMALL_TALK = {
    "greeting": {
        "en": "hi|hello|hey|hiya|hi there|hello there|hey there|good morning|good afternoon|good evening",
        "tr": "merhaba|merhabalar|selam|selamlar|slm|mrb|gunaydin|iyi gunler|iyi aksamlar",
        "de": "hallo|guten morgen|guten tag|guten abend|servus|moin",
        "fr": "bonjour|bonsoir|salut|coucou",
        "es": "hola|buenos dias|buenas tardes|buenas noches",
        "it": "ciao|buongiorno|buonasera",
    },
    "thanks": {
        "en": "thanks|thank you|thanks a lot|thank you very much|thanks so much|many thanks|thx|ty",
        "tr": "tesekkurler|tesekkur ederim|cok tesekkurler|cok tesekkur ederim|sagol|sag ol|sagolun|tsk",
        "de": "danke|danke schon|danke sehr|vielen dank",
        "fr": "merci|merci beaucoup",
        "es": "gracias|muchas gracias",
        "it": "grazie|grazie mille",
    },
}
_SMALL_TALK_INDEX = {
    phrase: (kind, language)
    for kind, languages in _SMALL_TALK.items()
    for language, phrases in languages.items()
    for phrase in phrases.split("|")
}


def small_talk_reply(text: str, images: bool = False):
    """The fixed reply for a message that is only a greeting or thanks, in its language; otherwise None.

    ``images``: the visual index is on, so the greeting may say that questions about images are answered.
    """
    words = [_plain(word.casefold()) for word in _WORD.findall(text or "") if not word.isdigit()]
    if not words or len(words) > 5 or any(len(word) > 20 for word in words):
        return None
    if re.search(r"\d", text or ""):
        return None
    found = _SMALL_TALK_INDEX.get(" ".join(words))
    if found is None:
        return None
    kind, language = found
    if kind == "greeting" and images:
        kind = "greeting_images"
    return TEXTS[kind][language]
