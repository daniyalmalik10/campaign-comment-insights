"""Keyword safety net for side-effect detection, applied after the LLM.

The net can only ADD a side-effect flag, never remove one. It looks for German and English symptom
words and risky situations (overdose, a child swallowing the product, use in pregnancy, rebound after
stopping) and maps them to English MedDRA-style terms.

Two refinements keep it from flagging everything:
  * negation: "Keine Nebenwirkungen", "kein Schwindel", "no dizziness" do not count; a clause break
    or "außer"/"aber"/"but"/"except" ends the negation ("Keine Nebenwirkungen, außer ... müde" counts);
  * intended effect: the complaint a product treats (sleepiness for a sleep aid, heartburn for a
    heartburn product, itching for an itch cream) counts only with a cue that it is unwanted
    (next morning, while driving, worse than before, after stopping).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

TOPICS = ("effect", "side_effect", "price_availability", "usage_question", "other", "spam")
SENTIMENTS = ("positive", "neutral", "negative")

# (regex, English term). Matched case-insensitively against the cleaned comment text.
SYMPTOMS: list[tuple[str, str]] = [
    (r"schwindel|schwindl|dizz|light-?headed", "DIZZINESS"),
    (r"müde|benommen|schläfrig|groggy|drowsy|sleepy|wie im nebel|benebelt|fell asleep|eingeschlafen|"
     r"nicht wach|matschig|tired|erschlagen|erschöpft|schlapp|exhausted|wiped out", "SOMNOLENCE"),
    (r"kopfschmerz|kopfweh|migräne|headache|migraine", "HEADACHE"),
    (r"übel(?!\s*nehmen)|übelkeit|nausea|nauseous|feel(ing|s)?\s+(\w+\s+){0,2}sick|made me sick", "NAUSEA"),
    (r"erbrochen|erbrechen|gebrochen|kotzen|übergeben|vomit|threw up|throw(ing)? up", "VOMITING"),
    (r"durchfall|dünnpfiff|dünnschiss|diarrh|the runs\b", "DIARRHOEA"),
    (r"verstopf|constipat", "CONSTIPATION"),
    (r"bauchkr[äa]mpf|bauchschmerz|magenschmerz|magenkr[äa]mpf|stomach (ache|pain|cramp)|abdominal pain|"
     r"cramps in my stomach", "ABDOMINAL PAIN"),
    (r"blähung|bloat|flatulen", "FLATULENCE"),
    (r"ausschlag|rash|rote? (flecken|pünktchen|punkte|stellen)|quaddel|nesselsucht|hives|red (spots|patches)|"
     r"blotch|fleckig",
     "RASH"),
    (r"pickel|pusteln|akne|acne|pimple", "ACNE"),
    (r"herzrasen|herzklopfen|herzstolpern|palpitation|racing heart|heart (was )?racing|pounding heart",
     "PALPITATIONS"),
    (r"kribbeln|taubheit|taub\b|tingl|numb", "PARAESTHESIA"),
    (r"haarausfall|hair loss|losing hair", "ALOPECIA"),
    (r"haut .{0,30}dünn|dünne haut|skin .{0,20}thin", "SKIN ATROPHY"),
    (r"heller als|weiße flecken|lighter than|white patches|verfärb|discolou?r", "SKIN HYPOPIGMENTATION"),
    (r"trocken|peeling|schuppt|schält sich|dry skin|flaky", "DRY SKIN"),
    (r"trockene[nr]? mund|mund .{0,15}trocken|dry mouth", "DRY MOUTH"),
    (r"metallisch|geschmack im mund|metallic taste|taste (is|was) (off|weird)", "DYSGEUSIA"),
    (r"atemnot|luftnot|kurzatmig|keine luft|short(ness)? of breath|can't breathe|breathless", "DYSPNOEA"),
    (r"geschwollen|schwellung|anschwell|swell|swollen", "SWELLING"),
    (r"ohrensausen|tinnitus|ringing in (my )?ears", "TINNITUS"),
    (r"verwirrt|durcheinander|confus|disorient", "CONFUSIONAL STATE"),
    (r"albtr[äa]um|alptr[äa]um|nightmare|bad dreams|weird dreams", "NIGHTMARE"),
    (r"verschwommen|unscharf|blurr(ed|y) vision|blurry", "VISION BLURRED"),
    (r"zittern|tremor|shak(y|ing)", "TREMOR"),
    (r"unruh|restless|nervös|jittery", "RESTLESSNESS"),
    (r"wasser lassen|pinkeln|urinate|peeing|urinat", "URINARY RETENTION"),
    (r"muskelkr[äa]mpf|wadenkr[äa]mpf|muscle cramp|muscle spasm", "MUSCLE SPASMS"),
    (r"allergi|allergic|anaphyla", "HYPERSENSITIVITY"),
    (r"(?<!sod)brenn|brannte|burning|stings?\b|stinging", "BURNING SENSATION"),
    (r"juck|itch", "PRURITUS"),
    (r"sodbrennen|heartburn|reflux", "DYSPEPSIA"),
    (r"schlaflos|kann (gar )?nicht (mehr )?schlafen|insomnia|can't sleep|cannot sleep", "INSOMNIA"),
    (r"nebenwirkung\w* (bekommen|gehabt|gemerkt|bemerkt)|(habe|hatte|hab|krieg\w*) .{0,20}nebenwirkung|"
     r"(got|had|having|experienc\w*|noticed) .{0,20}side ?effects?", "ADVERSE EVENT"),
]

# Situations that need review even without a named symptom. Not subject to negation.
SITUATIONS: list[tuple[str, str]] = [
    (r"aus versehen|versehentlich|doppelte dosis|zu viele (tabletten|kapseln|pillen)|zu viel genommen|überdos|"
     r"by mistake|accidentally|overdos|too many (pills|tablets|capsules)|took too many", "OVERDOSE"),
    (r"\b(sohn|tochter|kind|kleine[rn]?|baby|enkel|son|daughter|kid|toddler|child)\b.{0,60}"
     r"(geschluckt|verschluckt|gegessen|erwischt|swallowed|\bate\b|got hold|got into)", "ACCIDENTAL EXPOSURE TO PRODUCT BY CHILD"),
    (r"(schwanger|stillzeit|stille|pregnan|breastfeed|nursing).{0,60}(genommen|eingenommen|benutzt|took|taken|used|using)|"
     r"(genommen|eingenommen|benutzt|took|taken|used)\b.{0,60}(schwanger|pregnan|stillzeit|breastfeed)",
     "EXPOSURE DURING PREGNANCY"),
    (r"(absetzen|abgesetzt|aufgehört|nicht mehr nehme|stopp(ed|ing) (taking|using)|after stopping|came off)"
     r".{0,80}(schlimm|stärker|zurück|worse|stronger|came back|back again)", "REBOUND EFFECT"),
    (r"schlimmer als (vorher|davor|zuvor)|schlimmer geworden|worse than before|got worse|made it worse",
     "CONDITION AGGRAVATED"),
]

NEGATORS = re.compile(r"\b(kein\w*|nicht|ohne|nie|niemals|no|not|never|without|none|\w+n't)\b", re.I)
CLAUSE_BREAK = re.compile(r"[,.;!?\n]|\b(außer|ausser|aber|nur|bis auf|but|except|apart from|only)\b", re.I)

DAYTIME_CUE = re.compile(r"morgen|morning|nächsten tag|next day|tagsüber|den ganzen tag|all day|during the day|"
                         r"auto|fahren|steuer|wheel|driving|arbeit|at work|mittags", re.I)
AGGRAVATION_CUE = re.compile(r"schlimm|stärker|doppelt|worse|stronger|after stopping|absetzen|abgesetzt|"
                             r"aufgetragen|auftragen|where i (applied|put)|nach dem eincremen", re.I)

# The complaint each kind of product treats, and the cue that makes it an unwanted effect.
INTENDED: dict[str, dict[str, re.Pattern]] = {
    "sleep": {"SOMNOLENCE": DAYTIME_CUE, "INSOMNIA": AGGRAVATION_CUE},
    "heartburn": {"DYSPEPSIA": AGGRAVATION_CUE, "BURNING SENSATION": AGGRAVATION_CUE},
    "itch": {"PRURITUS": AGGRAVATION_CUE},
}

_SYMPTOMS = [(re.compile(p, re.I), t) for p, t in SYMPTOMS]
_SITUATIONS = [(re.compile(p, re.I), t) for p, t in SITUATIONS]


@dataclass(frozen=True)
class Match:
    term: str
    snippet: str

    def __str__(self) -> str:
        return f"{self.snippet} → {self.term}"


@dataclass
class FinalLabel:
    topic: str
    sentiment: str
    side_effect_flag: bool
    reason: str
    reported_effects: list[str]
    safety_terms: list[str] = field(default_factory=list)
    safety_flag: bool = False          # the net found something
    safety_added: bool = False         # the net turned the flag on


def indication_kind(indication: str | None) -> str | None:
    s = (indication or "").lower()
    if re.search(r"sleep|schlaf|insomn", s):
        return "sleep"
    if re.search(r"heartburn|sodbrennen|reflux|acid", s):
        return "heartburn"
    if re.search(r"itch|eczema|juck|ekzem|derma", s):
        return "itch"
    return None


def _negated(text: str, start: int) -> bool:
    """Is there a negator between the start of the clause and the match?"""
    clause_start = 0
    for m in CLAUSE_BREAK.finditer(text, 0, start):
        clause_start = m.end()
    return bool(NEGATORS.search(text, clause_start, start))


def scan(text: str, indication: str | None = None) -> list[Match]:
    """Possible side effects in a text, one Match per English term (first occurrence)."""
    if not text:
        return []
    intended = INTENDED.get(indication_kind(indication), {})
    found: dict[str, Match] = {}
    for rx, term in _SYMPTOMS:
        if term in found:
            continue
        for m in rx.finditer(text):
            if _negated(text, m.start()):
                continue
            if term in intended and not intended[term].search(text):
                continue
            found[term] = Match(term, m.group())
            break
    for rx, term in _SITUATIONS:
        if term in found:
            continue
        if m := rx.search(text):
            found[term] = Match(term, m.group())
    return list(found.values())


def apply_safety_net(llm: dict, text: str, indication: str | None = None) -> FinalLabel:
    """Combine the model's label with the keyword net. Flags can only be added, never removed.

    llm: dict with topic, sentiment, side_effect_flag, reason, reported_effects (as the model said).
    """
    matches = scan(text, indication)
    llm_flag = bool(llm["side_effect_flag"])
    topic, sentiment, reason = llm["topic"], llm["sentiment"], llm["reason"]
    effects = list(dict.fromkeys(e.strip().upper() for e in llm.get("reported_effects") or [] if e.strip()))
    notes = []

    flag = llm_flag
    added = False
    if matches and not flag:
        flag, added = True, True
        notes.append("Safety net: mentions " + ", ".join(f"'{m.snippet}' ({m.term})" for m in matches) + ".")
    if topic == "side_effect" and not flag:          # topic side_effect implies the flag
        flag = True
        notes.append("Topic is side_effect, so flagged.")
    if flag and topic != "side_effect":               # the flag implies topic side_effect
        notes.append(f"Topic changed from {topic} to side_effect.")
        topic = "side_effect"
    if flag:
        for m in matches:
            if m.term not in effects:
                effects.append(m.term)
    else:
        effects = []
    if notes:
        reason = " ".join(notes) + f" Model: {reason}"
    return FinalLabel(topic, sentiment, flag, reason, effects, [str(m) for m in matches], bool(matches), added)
