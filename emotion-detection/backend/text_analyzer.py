"""
text_analyzer.py
High-accuracy rule-based emotion analysis.

Approach:
  1. Crisis detection (highest priority)
  2. Negation-aware NRC-style weighted lexicon scoring
  3. Intensifier / diminisher boosting
  4. Emoji scoring
  5. Punctuation signals (!!!, ???, CAPS)
  6. TextBlob polarity as a tiebreaker / confidence calibrator
  7. Confidence calibration via score margin
"""

import re
from textblob import TextBlob

# ═══════════════════════════════════════════════════════════════════════════════
# CRISIS PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════
CRISIS_PATTERNS = [
    r"want\s+to\s+(suicide|kill\s+myself|end\s+my\s+life|die|hurt\s+myself|self.harm)",
    r"(going\s+to|gonna|will|about\s+to)\s+(kill\s+myself|end\s+it|suicide|end\s+my\s+life)",
    r"(thinking\s+about|thought\s+about|considering|planning\s+to)\s+(suicide|killing\s+myself|ending\s+my\s+life|self.harm|hurting\s+myself)",
    r"no\s+(reason|point|will)\s+to\s+(live|go\s+on|continue|exist)",
    r"(can'?t|cannot)\s+(go\s+on|take\s+it\s+anymore|bear\s+it|continue|live\s+like\s+this)",
    r"(life\s+is\s+not\s+worth|not\s+worth\s+living|not\s+worth\s+it\s+anymore)",
    r"\b(suicidal|self.harm|self.harming|self.hurt|self.injur)\b",
    r"\b(suicide|suicid)\b",
    r"end\s+(it\s+all|my\s+life|everything|my\s+suffering|my\s+pain)",
    r"(wish\s+i\s+(was|were)\s+dead|wish\s+i\s+could\s+die|wish\s+i\s+never\s+(existed|was\s+born))",
    r"(nobody\s+cares|no\s+one\s+cares).{0,30}(about\s+me|if\s+i)",
    r"(better\s+off\s+(without\s+me|dead|gone|if\s+i\s+(was|were)\s+dead))",
    r"(don'?t\s+want\s+to\s+(be\s+here|exist|live|wake\s+up))",
    r"(give\s+up\s+on\s+(life|everything|living|myself))",
    r"(tired\s+of\s+(living|being\s+alive|everything|life))",
    r"(can'?t\s+do\s+this\s+anymore|done\s+with\s+(life|everything|it\s+all))",
    r"(overdose|hang\s+myself|slit\s+my|jump\s+off|shoot\s+myself)",
]

# ═══════════════════════════════════════════════════════════════════════════════
# WEIGHTED LEXICON  {word: {emotion: weight}}
# Weights: 1.0 = strong signal, 0.5 = moderate, 0.3 = weak
# ═══════════════════════════════════════════════════════════════════════════════
LEXICON: dict[str, dict[str, float]] = {
    # ── JOY / HAPPINESS ──────────────────────────────────────────────────────
    "happy":        {"joy": 1.0},
    "happiness":    {"joy": 1.0},
    "joyful":       {"joy": 1.0},
    "joyous":       {"joy": 1.0},
    "delighted":    {"joy": 0.9},
    "elated":       {"joy": 1.0},
    "thrilled":     {"joy": 0.9, "excitement": 0.5},
    "ecstatic":     {"joy": 1.0},
    "cheerful":     {"joy": 0.8},
    "glad":         {"joy": 0.7},
    "pleased":      {"joy": 0.7},
    "wonderful":    {"joy": 0.8},
    "fantastic":    {"joy": 0.9},
    "amazing":      {"joy": 0.8, "surprise": 0.3},
    "awesome":      {"joy": 0.8},
    "great":        {"joy": 0.6},
    "yay":          {"joy": 0.9},
    "woohoo":       {"joy": 1.0},
    "overjoyed":    {"joy": 1.0},
    "blissful":     {"joy": 1.0},
    "content":      {"joy": 0.6},
    "grateful":     {"joy": 0.7},
    "thankful":     {"joy": 0.6},
    "blessed":      {"joy": 0.8},
    "euphoric":     {"joy": 1.0},
    "gleeful":      {"joy": 0.9},
    "jubilant":     {"joy": 1.0},
    "radiant":      {"joy": 0.7},
    "beaming":      {"joy": 0.8},
    "grinning":     {"joy": 0.7},
    "laughing":     {"joy": 0.7},
    "smiling":      {"joy": 0.7},
    "good":         {"joy": 0.4},
    "nice":         {"joy": 0.4},
    "love":         {"joy": 0.6, "love": 0.8},
    "loved":        {"joy": 0.6, "love": 0.8},
    "loving":       {"love": 0.9},

    # ── SADNESS ──────────────────────────────────────────────────────────────
    "sad":          {"sad": 1.0},
    "unhappy":      {"sad": 0.9},
    "depressed":    {"sad": 1.0},
    "depression":   {"sad": 1.0},
    "miserable":    {"sad": 1.0},
    "heartbroken":  {"sad": 1.0},
    "crying":       {"sad": 0.9},
    "tears":        {"sad": 0.7},
    "grief":        {"sad": 1.0},
    "grieving":     {"sad": 1.0},
    "sorrow":       {"sad": 0.9},
    "sorrowful":    {"sad": 0.9},
    "gloomy":       {"sad": 0.8},
    "hopeless":     {"sad": 1.0},
    "lonely":       {"sad": 0.9},
    "alone":        {"sad": 0.5},
    "devastated":   {"sad": 1.0},
    "upset":        {"sad": 0.7},
    "disappointed": {"sad": 0.8},
    "broken":       {"sad": 0.9},
    "empty":        {"sad": 0.8},
    "numb":         {"sad": 0.7},
    "worthless":    {"sad": 1.0},
    "helpless":     {"sad": 0.9},
    "lost":         {"sad": 0.6},
    "pain":         {"sad": 0.7},
    "hurt":         {"sad": 0.7},
    "suffering":    {"sad": 0.9},
    "despair":      {"sad": 1.0},
    "despairing":   {"sad": 1.0},
    "despondent":   {"sad": 1.0},
    "melancholy":   {"sad": 0.9},
    "wretched":     {"sad": 1.0},
    "anguish":      {"sad": 1.0},
    "torment":      {"sad": 0.9},
    "agony":        {"sad": 1.0},
    "misery":       {"sad": 1.0},
    "desolate":     {"sad": 1.0},
    "weeping":      {"sad": 0.9},
    "sobbing":      {"sad": 1.0},
    "heartache":    {"sad": 0.9},
    "mourning":     {"sad": 0.9},
    "regret":       {"sad": 0.7},
    "remorse":      {"sad": 0.8},
    "guilty":       {"sad": 0.6},
    "ashamed":      {"sad": 0.7},
    "shame":        {"sad": 0.7},
    "miss":         {"sad": 0.5},
    "missing":      {"sad": 0.5},
    "terrible":     {"sad": 0.7},
    "awful":        {"sad": 0.6, "disgust": 0.4},
    "horrible":     {"sad": 0.6, "disgust": 0.4},
    "bad":          {"sad": 0.4},

    # ── ANGER ────────────────────────────────────────────────────────────────
    "angry":        {"angry": 1.0},
    "anger":        {"angry": 1.0},
    "furious":      {"angry": 1.0},
    "rage":         {"angry": 1.0},
    "mad":          {"angry": 0.8},
    "annoyed":      {"angry": 0.7},
    "irritated":    {"angry": 0.7},
    "frustrated":   {"angry": 0.8},
    "outraged":     {"angry": 1.0},
    "livid":        {"angry": 1.0},
    "hate":         {"angry": 0.9},
    "hatred":       {"angry": 1.0},
    "infuriated":   {"angry": 1.0},
    "enraged":      {"angry": 1.0},
    "bitter":       {"angry": 0.7},
    "resentful":    {"angry": 0.8},
    "hostile":      {"angry": 0.8},
    "aggressive":   {"angry": 0.7},
    "irate":        {"angry": 0.9},
    "seething":     {"angry": 1.0},
    "fuming":       {"angry": 0.9},
    "wrathful":     {"angry": 1.0},
    "wrath":        {"angry": 1.0},
    "pissed":       {"angry": 0.9},
    "disgusted":    {"angry": 0.5, "disgust": 0.8},
    "appalled":     {"angry": 0.6, "disgust": 0.6},

    # ── FEAR ─────────────────────────────────────────────────────────────────
    "afraid":       {"fear": 1.0},
    "scared":       {"fear": 1.0},
    "fear":         {"fear": 1.0},
    "fearful":      {"fear": 1.0},
    "terrified":    {"fear": 1.0},
    "horrified":    {"fear": 1.0},
    "anxious":      {"fear": 0.7, "anxiety": 0.8},
    "anxiety":      {"fear": 0.6, "anxiety": 1.0},
    "nervous":      {"fear": 0.7},
    "worried":      {"fear": 0.7},
    "panic":        {"fear": 1.0},
    "panicking":    {"fear": 1.0},
    "dread":        {"fear": 0.9},
    "frightened":   {"fear": 1.0},
    "phobia":       {"fear": 0.9},
    "terror":       {"fear": 1.0},
    "uneasy":       {"fear": 0.6},
    "apprehensive": {"fear": 0.7},
    "paranoid":     {"fear": 0.8},
    "threatened":   {"fear": 0.8},
    "petrified":    {"fear": 1.0},
    "trembling":    {"fear": 0.7},
    "shaking":      {"fear": 0.5},
    "nightmare":    {"fear": 0.7},
    "horror":       {"fear": 0.9},

    # ── SURPRISE ─────────────────────────────────────────────────────────────
    "surprised":    {"surprise": 1.0},
    "shocking":     {"surprise": 0.9},
    "shocked":      {"surprise": 1.0},
    "astonished":   {"surprise": 1.0},
    "amazed":       {"surprise": 0.9, "joy": 0.3},
    "stunned":      {"surprise": 1.0},
    "unexpected":   {"surprise": 0.8},
    "unbelievable": {"surprise": 0.9},
    "wow":          {"surprise": 0.9},
    "omg":          {"surprise": 0.9},
    "whoa":         {"surprise": 0.8},
    "incredible":   {"surprise": 0.7, "joy": 0.3},
    "unreal":       {"surprise": 0.8},
    "speechless":   {"surprise": 0.8},
    "jaw":          {"surprise": 0.6},
    "mind":         {"surprise": 0.3},
    "blown":        {"surprise": 0.7},
    "cannot believe": {"surprise": 0.9},
    "can't believe":  {"surprise": 0.9},

    # ── DISGUST ──────────────────────────────────────────────────────────────
    "disgusting":   {"disgust": 1.0},
    "gross":        {"disgust": 0.9},
    "revolting":    {"disgust": 1.0},
    "nasty":        {"disgust": 0.8},
    "yuck":         {"disgust": 0.9},
    "eww":          {"disgust": 0.9},
    "ew":           {"disgust": 0.8},
    "repulsive":    {"disgust": 1.0},
    "vile":         {"disgust": 1.0},
    "sickening":    {"disgust": 0.9},
    "nauseating":   {"disgust": 0.9},
    "nauseous":     {"disgust": 0.7},
    "sick":         {"disgust": 0.5},
    "filthy":       {"disgust": 0.8},
    "putrid":       {"disgust": 1.0},

    # ── EXCITEMENT ───────────────────────────────────────────────────────────
    "excited":      {"excitement": 1.0},
    "excitement":   {"excitement": 1.0},
    "pumped":       {"excitement": 0.9},
    "stoked":       {"excitement": 0.9},
    "hyped":        {"excitement": 0.9},
    "enthusiastic": {"excitement": 0.9},
    "eager":        {"excitement": 0.8},
    "energized":    {"excitement": 0.8},
    "fired":        {"excitement": 0.7},
    "psyched":      {"excitement": 0.9},
    "amped":        {"excitement": 0.8},
    "buzzing":      {"excitement": 0.7},
    "can't wait":   {"excitement": 0.9},
    "cannot wait":  {"excitement": 0.9},
    "looking forward": {"excitement": 0.8},

    # ── LOVE ─────────────────────────────────────────────────────────────────
    "adore":        {"love": 1.0},
    "adoring":      {"love": 0.9},
    "cherish":      {"love": 1.0},
    "affection":    {"love": 0.9},
    "romantic":     {"love": 0.8},
    "crush":        {"love": 0.7},
    "darling":      {"love": 0.8},
    "sweetheart":   {"love": 0.9},
    "miss you":     {"love": 0.7, "sad": 0.3},
    "caring":       {"love": 0.7},
    "devoted":      {"love": 0.8},
    "passionate":   {"love": 0.8, "excitement": 0.3},
    "tender":       {"love": 0.7},
    "warmth":       {"love": 0.6},
    "heart":        {"love": 0.4},

    # ── ANXIETY ──────────────────────────────────────────────────────────────
    "stress":       {"anxiety": 0.9},
    "stressed":     {"anxiety": 1.0},
    "overwhelmed":  {"anxiety": 0.9},
    "tense":        {"anxiety": 0.7},
    "restless":     {"anxiety": 0.7},
    "overthinking": {"anxiety": 0.9},
    "pressure":     {"anxiety": 0.6},
    "on edge":      {"anxiety": 0.9},
    "burnout":      {"anxiety": 0.8},
    "exhausted":    {"anxiety": 0.5, "sad": 0.4},
    "drained":      {"anxiety": 0.6, "sad": 0.4},
    "insecure":     {"anxiety": 0.7},
    "uncertain":    {"anxiety": 0.5},
    "doubt":        {"anxiety": 0.4},
    "worried":      {"anxiety": 0.8, "fear": 0.5},
    "worrying":     {"anxiety": 0.8},

    # ── BOREDOM ──────────────────────────────────────────────────────────────
    "bored":        {"boredom": 1.0},
    "boring":       {"boredom": 0.9},
    "boredom":      {"boredom": 1.0},
    "dull":         {"boredom": 0.8},
    "tedious":      {"boredom": 0.9},
    "monotonous":   {"boredom": 0.9},
    "uninteresting":{"boredom": 0.8},
    "meh":          {"boredom": 0.7},
    "blah":         {"boredom": 0.6},
    "indifferent":  {"boredom": 0.6},
    "apathetic":    {"boredom": 0.8},
    "apathy":       {"boredom": 0.8},
}

# ── Emoji → emotion scores ────────────────────────────────────────────────────
EMOJI_SCORES: dict[str, dict[str, float]] = {
    "😊": {"joy": 0.9}, "😄": {"joy": 1.0}, "😁": {"joy": 0.9},
    "😂": {"joy": 1.0}, "🤣": {"joy": 1.0}, "😍": {"love": 1.0, "joy": 0.5},
    "🥰": {"love": 1.0}, "😘": {"love": 0.8}, "😢": {"sad": 1.0},
    "😭": {"sad": 1.0}, "😔": {"sad": 0.8}, "😞": {"sad": 0.8},
    "😟": {"sad": 0.7}, "😠": {"angry": 1.0}, "😡": {"angry": 1.0},
    "🤬": {"angry": 1.0}, "😤": {"angry": 0.8}, "😨": {"fear": 1.0},
    "😱": {"fear": 1.0, "surprise": 0.5}, "😰": {"anxiety": 0.9, "fear": 0.5},
    "😲": {"surprise": 1.0}, "😮": {"surprise": 0.8}, "🤯": {"surprise": 1.0},
    "🤢": {"disgust": 1.0}, "🤮": {"disgust": 1.0}, "😬": {"anxiety": 0.6},
    "😑": {"boredom": 0.8}, "😐": {"boredom": 0.5}, "🥱": {"boredom": 1.0},
    "🤩": {"excitement": 1.0, "joy": 0.5}, "🎉": {"joy": 0.9, "excitement": 0.7},
    "❤️": {"love": 1.0}, "💔": {"sad": 1.0}, "💙": {"sad": 0.5},
    "😓": {"anxiety": 0.7}, "😥": {"sad": 0.8}, "😩": {"sad": 0.7, "anxiety": 0.5},
    "😫": {"sad": 0.7, "anxiety": 0.6}, "🙁": {"sad": 0.7},
}

# ── Intensifiers / diminishers ────────────────────────────────────────────────
INTENSIFIERS  = {"very", "really", "so", "extremely", "incredibly", "absolutely",
                 "totally", "utterly", "deeply", "profoundly", "insanely",
                 "super", "terribly", "awfully", "genuinely", "truly", "quite",
                 "seriously", "badly", "horribly", "overwhelmingly"}

DIMINISHERS   = {"slightly", "a bit", "a little", "somewhat", "kind of",
                 "kinda", "sort of", "barely", "hardly", "not very",
                 "not really", "not that", "mildly", "fairly", "rather"}

NEGATIONS     = {"not", "no", "never", "neither", "nor", "nothing", "nobody",
                 "nowhere", "without", "don't", "doesn't", "didn't", "won't",
                 "wouldn't", "can't", "cannot", "couldn't", "shouldn't",
                 "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't",
                 "hadn't", "barely", "hardly", "scarcely", "rarely"}


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _check_crisis(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower) for p in CRISIS_PATTERNS)


def _score_text(text: str) -> dict[str, float]:
    """
    Tokenise text and score each emotion using the weighted lexicon,
    with negation window (3 tokens), intensifier boosting, and emoji scoring.
    """
    scores: dict[str, float] = {}

    lower = text.lower()

    # ── Multi-word phrases first ──────────────────────────────────────────────
    for phrase, emo_weights in LEXICON.items():
        if " " in phrase and phrase in lower:
            # Check for negation before the phrase
            idx = lower.find(phrase)
            window = lower[max(0, idx - 30):idx]
            negated = any(neg in window.split() for neg in NEGATIONS)
            mult = -0.5 if negated else 1.0
            for emo, w in emo_weights.items():
                scores[emo] = scores.get(emo, 0) + w * mult

    # ── Tokenise ──────────────────────────────────────────────────────────────
    tokens = re.findall(r"[a-z']+", lower)

    i = 0
    while i < len(tokens):
        token = tokens[i]

        # Look back up to 3 tokens for negation
        window_back = tokens[max(0, i - 3):i]
        negated = any(t in NEGATIONS for t in window_back)

        # Look back 1-2 tokens for intensifier/diminisher
        intensify = 1.0
        for t in tokens[max(0, i - 2):i]:
            if t in INTENSIFIERS:
                intensify = 1.5
                break
            if t in DIMINISHERS:
                intensify = 0.5
                break

        if token in LEXICON:
            mult = -0.4 if negated else intensify
            for emo, w in LEXICON[token].items():
                scores[emo] = scores.get(emo, 0) + w * mult

        i += 1

    # ── Emoji scoring ─────────────────────────────────────────────────────────
    for emoji, emo_weights in EMOJI_SCORES.items():
        count = text.count(emoji)
        if count > 0:
            for emo, w in emo_weights.items():
                scores[emo] = scores.get(emo, 0) + w * count * 1.2  # emojis weighted higher

    # ── Punctuation signals ───────────────────────────────────────────────────
    exclaim = text.count("!")
    if exclaim >= 2:
        # Amplify the current top emotion
        for emo in scores:
            scores[emo] *= (1 + exclaim * 0.1)

    # CAPS ratio
    alpha = [c for c in text if c.isalpha()]
    if alpha and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.5:
        for emo in scores:
            scores[emo] *= 1.3

    return scores


def _calibrate_confidence(scores: dict[str, float], polarity: float) -> tuple[str, float]:
    """
    Pick dominant emotion and compute a calibrated confidence score
    based on the margin between top-1 and top-2 scores.
    """
    if not scores or all(v <= 0 for v in scores.values()):
        # Pure sentiment fallback
        if polarity >= 0.3:
            return "joy", 0.55
        elif polarity <= -0.3:
            return "sad", 0.55
        else:
            return "neutral", 0.50

    # Filter out negative scores (negated emotions)
    pos_scores = {k: v for k, v in scores.items() if v > 0}
    if not pos_scores:
        return "neutral", 0.45

    sorted_scores = sorted(pos_scores.items(), key=lambda x: x[1], reverse=True)
    top_emo, top_val = sorted_scores[0]
    second_val = sorted_scores[1][1] if len(sorted_scores) > 1 else 0

    total = sum(pos_scores.values())
    raw_conf = top_val / total if total > 0 else 0.5

    # Margin bonus: larger gap → higher confidence
    margin = (top_val - second_val) / (top_val + 1e-6)
    conf = raw_conf * 0.7 + margin * 0.3

    # Polarity alignment bonus
    positive_emos = {"joy", "love", "excitement"}
    negative_emos = {"sad", "angry", "fear", "anxiety", "disgust"}
    if top_emo in positive_emos and polarity > 0.1:
        conf = min(conf + 0.08, 1.0)
    elif top_emo in negative_emos and polarity < -0.1:
        conf = min(conf + 0.08, 1.0)

    return top_emo, round(min(max(conf, 0.35), 0.98), 4)


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_emotion(text: str) -> dict:
    """
    Analyse text and return dominant emotion + confidence.

    Returns:
        {
          "emotion": str,
          "confidence": float,
          "polarity": float,
          "subjectivity": float,
          "crisis": bool
        }
    """
    text = text.strip()
    if not text:
        raise ValueError("Text cannot be empty.")

    # 1. Crisis check — always first
    if _check_crisis(text):
        blob = TextBlob(text)
        return {
            "emotion":      "distress",
            "confidence":   0.97,
            "polarity":     round(blob.sentiment.polarity, 4),
            "subjectivity": round(blob.sentiment.subjectivity, 4),
            "crisis":       True,
        }

    # 2. TextBlob for polarity/subjectivity
    blob         = TextBlob(text)
    polarity     = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity

    # 3. Lexicon scoring
    scores = _score_text(text)

    # 4. Calibrate
    emotion, confidence = _calibrate_confidence(scores, polarity)

    return {
        "emotion":      emotion,
        "confidence":   confidence,
        "polarity":     round(polarity, 4),
        "subjectivity": round(subjectivity, 4),
        "crisis":       False,
    }
