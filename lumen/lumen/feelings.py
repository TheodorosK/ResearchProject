"""Searching by feeling: "street photography that brings about melancholy", "photos that feel hopeful".

Two steps, both on the query (nothing needs re-indexing):

1. `clean()` takes the conversation out of a request: "I want to find street photography photos that
   bring about melancholy?" becomes "street photography melancholy". The image model reads every word,
   and "I want to find" or "photos that bring about" only blur what it looks for.
2. `visual()` turns feeling words into what that feeling tends to look like in a photograph. The image
   model has rarely seen the word "melancholy" next to a picture, but it knows "a lone figure on an
   empty street on a grey rainy day" and "muted, desaturated colours". Search mixes these
   descriptions into the query, keeping whatever else was asked for ("street photography").
"""
import re

# feeling -> (words that name it, in English and Greek; visual descriptions). Greek words match by
# their start, so one stem covers the forms (μελαγχολ- matches μελαγχολία, μελαγχολικός, ...).
FEELINGS = {
    "melancholy": (
        ["melancholy", "melancholic", "melancholia", "wistful", "lonely", "loneliness", "solitude", "solitary",
         "forlorn", "bleak", "desolate", "longing", "μελαγχολ", "μοναξι", "μοναχικ", "θλιμμέν", "νοσταλγ"],
        ["a melancholic, lonely and quiet scene",
         "a solitary figure alone in an empty street on a grey rainy day",
         "muted, desaturated colours and soft overcast light",
         "a wistful, contemplative mood with long shadows and empty space",
         "a pensive person lost in thought, in black and white"]),
    "sadness": (
        ["sad", "sadness", "sorrow", "sorrowful", "grief", "grieving", "mourning", "heartbreak", "heartbroken",
         "unhappy", "depressed", "depressing", "gloomy", "tears", "crying", "λύπη", "λυπημέν", "θλίψη", "στενοχ",
         "κλάμα", "κλαίει"],
        ["a sad, sorrowful scene",
         "a person crying or grieving, head down",
         "a pensive, troubled face in a black and white portrait",
         "a cemetery with old gravestones",
         "ruins, destruction and an abandoned, desolate place"]),
    "joy": (
        ["joy", "joyful", "happy", "happiness", "cheerful", "glad", "delight", "delightful", "fun", "funny",
         "amusing", "amusement", "playful", "laughter", "laughing", "χαρά", "χαρούμεν", "ευτυχ", "διασκέδ",
         "αστεί", "γέλιο", "γελάει"],
        ["people laughing and having fun together",
         "a joyful, cheerful and playful moment",
         "a colourful carnival or amusement park with a carousel and a Ferris wheel",
         "festive Christmas decorations and twinkling lights",
         "people in funny costumes at a fair or a parade"]),
    "awe": (
        ["awe", "awesome", "awe-inspiring", "wonder", "majestic", "sublime", "grand", "breathtaking", "epic",
         "vast", "δέος", "μεγαλειώδ", "επιβλητικ", "μαγευτικ"],
        ["a breathtaking, majestic and vast landscape",
         "towering mountains under a dramatic sky",
         "a tiny person dwarfed by an immense view",
         "a sublime, awe-inspiring sight in nature"]),
    "calm": (
        ["calm", "peaceful", "peace", "serene", "serenity", "tranquil", "tranquility", "relaxed", "relaxing",
         "content", "contentment", "quiet", "still", "γαλήν", "ήρεμ", "ηρεμ", "ησυχ", "χαλαρ"],
        ["a calm, peaceful and serene scene",
         "still water with soft gentle light",
         "a cute animal resting peacefully",
         "a child happily absorbed in a simple moment",
         "flowers and gentle nature in soft light",
         "a cosy, contented moment at home"]),
    "excitement": (
        ["excitement", "exciting", "excited", "thrill", "thrilling", "energetic", "energy", "adrenaline",
         "lively", "action", "festive", "celebration", "ενθουσια", "συγκίνηση", "ζωντάν", "γιορτ", "πάρτι"],
        ["an exciting, energetic action scene",
         "a crowd celebrating at a lively festival or concert",
         "fast motion, people jumping and cheering",
         "fireworks and bright lights at a celebration"]),
    "fear": (
        ["fear", "scary", "scared", "frightening", "afraid", "eerie", "creepy", "spooky", "ominous", "menacing",
         "dread", "unsettling", "horror", "tense", "tension", "φόβος", "φοβ", "τρομακτικ", "ανατριχιαστικ",
         "απειλητικ", "ένταση"],
        ["an eerie, scary and ominous scene",
         "a dark, foggy place at night that feels menacing",
         "a threatening storm or danger",
         "a frightened person in a tense moment"]),
    "anger": (
        ["anger", "angry", "rage", "furious", "fury", "aggressive", "aggression", "protest", "violent",
         "violence", "θυμός", "θυμωμέν", "οργή", "οργισμέν", "επιθετικ", "διαμαρτυρ"],
        ["an angry person shouting",
         "a violent, aggressive confrontation",
         "an angry protest crowd",
         "a furious, intense and hostile scene"]),
    "disgust": (
        ["disgust", "disgusting", "gross", "repulsive", "filthy", "dirty", "rotten", "revolting", "αηδ",
         "αηδιαστικ", "βρώμικ", "σάπι"],
        ["a disgusting, filthy and dirty place",
         "rotten food and garbage",
         "something repulsive and gross",
         "a person with a disgusted face"]),
    "love": (
        ["love", "loving", "romance", "romantic", "tender", "tenderness", "affection", "affectionate",
         "intimate", "intimacy", "αγάπη", "ρομαντικ", "τρυφερ", "στοργ", "ερωτευμέν"],
        ["a tender, loving moment between two people",
         "a couple hugging or kissing",
         "a parent holding a child with affection",
         "a warm, intimate and romantic scene"]),
    "nostalgia": (
        ["nostalgia", "nostalgic", "memories", "bygone", "vintage", "retro", "old times", "νοσταλγ",
         "αναμνήσ", "παλι"],
        ["a nostalgic vintage film photograph with faded colours",
         "an old-fashioned scene from the past",
         "warm faded tones like an old family photo"]),
    "hope": (
        ["hope", "hopeful", "optimistic", "optimism", "uplifting", "inspiring", "new beginning", "ελπίδα",
         "αισιοδοξ", "ελπιδοφόρ"],
        ["a hopeful, uplifting scene with light breaking through",
         "sunrise light after a storm",
         "a person looking toward a bright horizon"]),
}

# What each feeling looks like on a face: the facial-expression label Lumen reads from every face
# (see faces.EXPRESSIONS), and how to describe a person showing it. None: no face shows it reliably.
FACES = {
    "melancholy": ("sadness", "a pensive, melancholic person lost in thought"),
    "sadness": ("sadness", "a sad person, crying or close to tears"),
    "joy": ("happiness", "a person laughing with joy"),
    "awe": ("surprise", "a person looking up in awe and wonder"),
    "calm": ("neutral", "a calm, relaxed person with a peaceful face"),
    "excitement": ("happiness", "an excited person cheering"),
    "fear": ("fear", "a frightened, scared person"),
    "anger": ("anger", "an angry person shouting"),
    "disgust": ("disgust", "a person with a disgusted face"),
    "love": ("happiness", "two people looking at each other tenderly"),
    "nostalgia": (None, "a person lost in memories, looking at old photographs"),
    "hope": ("happiness", "a hopeful person looking toward the light"),
}

# How a result's reason names the feeling: "Strongly melancholic".
ADJECTIVES = {"melancholy": "melancholic", "sadness": "sad", "joy": "joyful", "awe": "awe-inspiring", "calm": "calm",
              "excitement": "exciting", "fear": "eerie", "anger": "angry", "disgust": "disgusting", "love": "tender",
              "nostalgia": "nostalgic", "hope": "hopeful"}
FACE_WORDS = {"sadness": "Sad faces", "happiness": "Happy faces", "surprise": "Amazed faces", "neutral": "Calm faces",
              "fear": "Frightened faces", "anger": "Angry faces", "disgust": "Disgusted faces", "contempt": "Scornful faces"}

# Which learned emotion prototype (tools/build_emotion_prototypes.py, from EmoSet photos) a feeling
# draws on. Feelings EmoSet doesn't cover (love, nostalgia, hope) use their descriptions only.
PROTOTYPES = {"melancholy": "sadness", "sadness": "sadness", "joy": "amusement", "awe": "awe", "calm": "contentment",
              "excitement": "excitement", "fear": "fear", "anger": "anger", "disgust": "disgust"}
_PROTO_FILE = __import__("pathlib").Path(__file__).parent / "data" / "emotion_prototypes.npz"
_protos = {}


def prototype(text: str, model_key: str):
    """The mean of the learned prototypes for the feelings a query names, for this image model, or
    None (no feeling, or no prototypes for this model)."""
    import numpy as np

    if "data" not in _protos:
        try:
            _protos["data"] = {k: v.astype(np.float32) for k, v in np.load(_PROTO_FILE).items()}
        except (OSError, ValueError):
            _protos["data"] = {}
    from . import calibration

    # Each feeling's EmoSet prototype, nudged toward the results you approved for it (calibration.py).
    vs = [calibration.personalise(f, _protos["data"].get(f"{model_key}:{PROTOTYPES[f]}"))
          for f, _ in found(text) if f in PROTOTYPES]
    vs = [v for v in vs if v is not None]
    if not vs:
        return None
    v = np.mean(vs, axis=0)
    return v / (np.linalg.norm(v) or 1.0)


# Where a feeling should be found: in the whole photo, in the people in it, or either.
SCOPES = ("photo", "people", "both")


def face_prompts(text: str):
    """(rest of the query, [descriptions of people showing the feelings it names], [expression labels])."""
    hits = found(text)
    if not hits:
        return text, [], []
    rest, _ = visual(text)
    return rest, [FACES[f][1] for f, _ in hits], [FACES[f][0] for f, _ in hits if FACES[f][0]]


# Conversation around a request: taken out before searching.
_LEAD = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:i\s*(?:'d| would)?\s*(?:want|like|wish|need)\s+to\s+"
    r"(?:find|see|search(?:\s+for)?|look\s+for|get)|i\s*'?\s*a?m\s+looking\s+for|i\s+am\s+looking\s+for|"
    r"(?:please\s+)?(?:find|show|give|get|search|look)(?:\s+me)?(?:\s+for)?|"
    r"θέλω\s+να\s+(?:βρω|δω)|ψάχνω(?:\s+για)?|δείξε\s+μου|βρες\s+μου|βρες)\s+",
    re.IGNORECASE)
_LINKS = re.compile(
    r"\b(?:(?:photos?|pictures?|pics?|images?|shots?|ones?)\s+)?(?:that|which|who)\s+"
    r"(?:(?:bring|brings)\s+(?:about|out|up)|evokes?|conveys?|expresses?|expressing|captures?|show|shows|have|has|"
    r"feel(?:s)?(?:\s+like)?|(?:make|makes)\s+(?:me|you|one)\s+feel|give\s+(?:me\s+)?(?:a\s+)?(?:sense|feeling)\s+of|"
    r"are|is|look(?:s)?(?:\s+like)?)\b"
    r"|\bwith\s+(?:a\s+)?(?:sense|feeling|mood|atmosphere)\s+of\b"
    r"|\b(?:a\s+)?(?:sense|feeling)\s+of\b"
    r"|\bφωτογραφίες\s+(?:που|με)\s+(?:βγάζουν|αποπνέουν|δείχνουν|έχουν)?\b",
    re.IGNORECASE)
_FILLER = re.compile(r"\b(?:photos?|pictures?|pics?|images?|shots?|some|any|of|the|a|an|me|my|i|am|i'm|im|feel|feeling|"
                     r"φωτογραφίες|φωτογραφία|εικόνες|μου|που|με)\b", re.IGNORECASE)


def clean(text: str) -> str:
    """The descriptive part of a conversational request ("I want to find X that bring about Y?" -> "X Y")."""
    t = text.strip().rstrip("?!.").strip()
    t, lead = _LEAD.subn("", t, count=1)
    t, links = _LINKS.subn(" ", t)
    if not (lead or links):
        return " ".join(text.split())            # an ordinary search: leave it exactly as typed
    words = [w for w in t.split() if not _FILLER.fullmatch(w.strip(",.;:"))]
    return " ".join(words) if words else " ".join(text.split())


def _norm(w: str) -> str:
    w = w.lower().strip(",.;:!?\"'()")
    return re.sub(r"[ΆάΈέΉήΊίΌόΎύΏώ]", lambda m: "αεηιουω"["ΆάΈέΉήΊίΌόΎύΏώ".index(m.group(0)) // 2], w)


_INDEX = [(feeling, [_norm(x) for x in words]) for feeling, (words, _) in FEELINGS.items()]


def found(text: str):
    """[(feeling, the words that named it)] for the feelings a query mentions, in order."""
    words = [_norm(w) for w in text.split()]
    hits = []
    for feeling, keys in _INDEX:
        named = [w for w in words if any((w == k) if k.isascii() else w.startswith(k) for k in keys)]
        if named:
            hits.append((feeling, named))
    return hits


def visual(text: str):
    """(the rest of the query without feeling words, [visual descriptions]) or (text, []) when the
    query names no feeling."""
    hits = found(text)
    if not hits:
        return text, []
    named = {w for _, ws in hits for w in ws}
    rest = " ".join(w for w in text.split()
                    if _norm(w) not in named and not _FILLER.fullmatch(w.strip(",.;:"))).strip(" ,")
    prompts = [p for feeling, _ in hits for p in FEELINGS[feeling][1]]
    return rest, prompts
