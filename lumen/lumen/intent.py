"""What a search asks for, as slots: subject, feeling, movement, framing, atmosphere, composition, style.

    parse("I want to find street photography photos that bring about melancholy?")
    -> subject "street photography", feelings ["melancholy"], movement None,
       implied_movement ["still", "slow_walk"], style ["street"], ...

Literal searches ("a dog on the beach") keep their text exactly; slots are still read from them
("running dog" asks for movement), but only words that name a slot do anything beyond the text.
Each slot names a signal label (signals.py) that search can boost.
"""
import re

from . import feelings

# word (or phrase) -> (family, label). Multi-word phrases first. Greek words match by their start.
SLOT_WORDS = [
    # movement
    (r"walking away|walks away", ("motion", "slow_walk")), (r"long exposure|motion blur|blurred motion|blurry movement", ("motion", "blur")),
    (r"stillness|still|static|motionless|standing|sitting|seated|quiet moment", ("motion", "still")),
    (r"walking|walk|strolling|stroll|wandering|commuters?", ("motion", "slow_walk")),
    (r"running|run|jumping|jump|dancing|dance|rushing|chaotic|chaos|hectic|busy|energetic|action|fast", ("motion", "dynamic")),
    (r"ακίνητ|στέκεται|κάθεται|ηρεμία", ("motion", "still")), (r"περπατ", ("motion", "slow_walk")),
    (r"τρέχ|χορ|χαοτικ|πολυσύχναστ", ("motion", "dynamic")),
    # framing
    (r"alone|lone|solitary|single person|one person|lonely figure", ("framing", "solo_subject")),
    (r"crowd|crowded|packed|masses", ("framing", "crowd")),
    (r"empty|deserted|nobody|no one|no people", ("framing", "empty_scene")),
    (r"negative space|minimalist|minimal|lots of space", ("framing", "negative_space")),
    (r"μόνος|μόνη|μοναχικ", ("framing", "solo_subject")), (r"πλήθος|κόσμος", ("framing", "crowd")), (r"άδει|έρημ", ("framing", "empty_scene")),
    # atmosphere
    (r"overcast|grey day|gray day|cloudy", ("mood", "overcast")), (r"rain|rainy|raining|wet streets?", ("mood", "rain")),
    (r"fog|foggy|mist|misty|haze|hazy", ("mood", "fog")), (r"low key|low-key", ("mood", "low_key")),
    (r"golden hour|golden light|sunset light", ("mood", "golden_hour")), (r"night|nighttime|after dark", ("mood", "night")),
    (r"snow|snowy", ("mood", "snow")),
    (r"βροχ", ("mood", "rain")), (r"ομίχλ", ("mood", "fog")), (r"νύχτα|νυχτεριν", ("mood", "night")), (r"χιόν", ("mood", "snow")),
    # composition
    (r"silhouettes?|silhouetted", ("comp", "silhouette")), (r"reflections?|reflected|mirrored", ("comp", "reflection")),
    (r"through a window|through the window|doorway|frame within (?:a|the) frame|framed by", ("comp", "frame_within_frame")),
    (r"leading lines?|converging lines", ("comp", "leading_lines")), (r"symmetry|symmetrical", ("comp", "symmetry")),
    (r"αντανάκλασ|καθρέφτισ", ("comp", "reflection")), (r"σιλουέτ", ("comp", "silhouette")),
    # colour and tone, measured on the pixels (look.py)
    (r"high[- ]contrast black (?:and|&) white|high[- ]contrast b&w|high[- ]contrast monochrome", ("look", "high_contrast_bw")),
    (r"black (?:and|&) white|b&w|b/w|monochrome|greyscale|grayscale", ("look", "monochrome")),
    (r"muted(?: colou?rs| tones)?|desaturated|pastel(?: colou?rs| tones)?|faded colou?rs", ("look", "muted_tones")),
    (r"vibrant(?: colou?rs)?|colou?rful|saturated colou?rs", ("look", "vibrant")),
    (r"complementary colou?rs|teal and orange|orange and teal|blue and orange|orange and blue", ("look", "complementary")),
    (r"ασπρόμαυρ", ("look", "monochrome")), (r"πολύχρωμ", ("look", "vibrant")),
    # style
    (r"street photography|street photos?|street photographs?|street scenes?", ("style", "street")), (r"documentary|photojournalism", ("style", "documentary")),
    (r"fine art", ("style", "fine_art_minimalist")), (r"cinematic|filmic|film stills?|movie stills?", ("style", "cinematic")),
    (r"κινηματογραφικ", ("style", "cinematic")), (r"architecture|architectural|buildings?", ("style", "architectural")),
    (r"environmental portraits?|portraits?", ("style", "environmental_portrait")), (r"landscapes?", ("style", "landscape")),
    (r"noir", ("style", "night_noir")), (r"abstract", ("style", "abstract")), (r"still life", ("style", "still_life")),
    (r"sports?|action shots?", ("style", "action")),
    (r"φωτογραφία δρόμου|δρόμου", ("style", "street")), (r"τοπί", ("style", "landscape")), (r"πορτραίτ|πορτρέτ", ("style", "environmental_portrait")),
]
_COMPILED = [(re.compile(r"(?<!\w)(?:" + pat + r")" + (r"(?!\w)" if pat.isascii() else r"\w*"), re.IGNORECASE), slot)
             for pat, slot in SLOT_WORDS]
_SMALL = {"a", "an", "the", "of", "with", "and", "in", "on", "at", "by", "to", "through", "heavy", "lots", "some", "very",
          "i", "i'm", "im", "am", "me", "my", "feel", "feeling", "so", "really", "είμαι", "νιώθω",
          "με", "σε", "στο", "στη", "στην", "και", "του", "της", "το", "τα", "η", "ο", "ένας", "μια", "ένα"}

# What a feeling tends to move like, when the search doesn't say.
IMPLIED_MOVEMENT = {
    "melancholy": ["still", "slow_walk"], "sadness": ["still"], "calm": ["still"], "awe": ["still"], "love": ["still"],
    "nostalgia": ["still"], "hope": ["still"], "fear": ["still"],
    "joy": ["dynamic"], "excitement": ["dynamic"], "anger": ["dynamic"],
}
# Feelings that are a blend of others, for prototypes ("nostalgic" = sadness + contentment).
BLENDS = {"nostalgia": ["sadness", "calm"]}


def parse(raw: str):
    """Slots of a search. Returns a dict:
    text      the descriptive text, conversation taken out ("street photography melancholy")
    subject   what's left once feelings and slot words are taken out ("street photography" keeps its
              style words, since they describe the subject)
    feelings  ["melancholy"]
    movement  explicit movement label or None; implied_movement: labels the feeling suggests
    framing, mood, comp, style: lists of labels; look: colour/tone labels measured on the pixels
    modifiers notes on how slots changed each other ("explicit movement overrides the feeling's")
    conversational: whether conversation was taken out (literal searches keep every word)
    """
    text = feelings.clean(raw)
    conversational = text != " ".join(raw.split())
    felt = [f for f, _ in feelings.found(text)]
    slots = {"framing": [], "mood": [], "comp": [], "style": [], "motion": [], "look": []}
    taken = []
    for rx, (fam, lab) in _COMPILED:
        for m in rx.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue                      # a longer phrase already claimed these words
            taken.append((m.start(), m.end()))
            if lab not in slots[fam]:
                slots[fam].append(lab)
    modifiers = []
    movement = slots["motion"][0] if slots["motion"] else None
    implied = []
    for f in felt:
        for lab in IMPLIED_MOVEMENT.get(f, []):
            if lab not in implied:
                implied.append(lab)
    if movement and implied and movement not in implied:
        modifiers.append(f"'{movement}' overrides the movement {', '.join(felt)} usually suggests")
    if movement:
        implied = []
    for f in felt:
        if f in BLENDS:
            modifiers.append(f"{f} blends {' and '.join(BLENDS[f])}")
    # The subject: the text without feeling words and slot words, except style words, which describe
    # the subject ("street photography"). Small words left dangling at either end are dropped.
    cut = text
    for a, b in sorted(taken, reverse=True):
        span = text[a:b]
        if not any(rx.fullmatch(span) and fam == "style" for rx, (fam, _) in _COMPILED):
            cut = cut[:a] + " " + cut[b:]
    felt_words = {w for _, ws in feelings.found(text) for w in ws}
    words = [w for w in cut.split() if feelings._norm(w) not in felt_words]
    while words and words[0].lower().strip(",.") in _SMALL and (conversational or felt or len(words) < len(cut.split())):
        words.pop(0)
    while words and words[-1].lower().strip(",.") in _SMALL:
        words.pop()
    literal_untouched = not (conversational or felt or taken)
    subject = (" ".join(text.split()) if literal_untouched else " ".join(words).strip(" ,")) or None
    return {"text": text, "subject": subject, "feelings": felt, "movement": movement, "implied_movement": implied,
            "framing": slots["framing"], "mood": slots["mood"], "comp": slots["comp"], "style": slots["style"],
            "look": slots["look"],
            "modifiers": modifiers, "conversational": conversational}


_GENERIC = {"photo", "photos", "photograph", "photographs", "photography", "picture", "pictures", "image", "images",
            "shot", "shots", "φωτογραφία", "φωτογραφίες"}


def is_only_style(subject: str) -> bool:
    """True when a subject is nothing but genre words ('street photography', 'cinematic shots'), so a
    search is about the genre itself rather than a thing photographed in it."""
    text = subject
    for rx, (fam, _) in _COMPILED:
        if fam == "style":
            text = rx.sub(" ", text)
    left = [w for w in re.split(r"[\s,]+", text.lower()) if w and w not in _SMALL and w not in _GENERIC]
    return not left
