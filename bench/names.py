"""Invented names, addresses and email-like text for the synthetic benchmark.

Everything here is made up: names are built from syllable parts, domains from word parts, and
the body text from generic office-correspondence templates. Nothing is taken from the corpus or
from the jmail data. Any resemblance of a generated name to a real person is accidental.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

FIRST_HEADS = [
    "Al", "Bren", "Cal", "Dar", "El", "Fen", "Gar", "Hal", "Is", "Jor", "Kel", "Lor", "Mar", "Nor",
    "Or", "Per", "Quin", "Ros", "Sel", "Tor", "Ul", "Ver", "Wen", "Yar", "Zel", "Ad", "Bel", "Cor",
    "Del", "Em", "Fal", "Gil", "Har", "Iv", "Jas", "Kor", "Lin", "Mel", "Nes", "Os", "Pel", "Ren",
    "Sav", "Tam", "Ves", "Wil", "Ash", "Bri", "Cas", "Dor", "Ev", "Flo", "Ger", "Hen", "Ilo", "Jun",
    "Lu", "Mir", "Nev", "Ot", "Pri", "Rho", "Sol", "Tes", "Vi", "Xan", "Ys", "Zor", "Am", "Ber",
]
FIRST_TAILS = [
    "a", "ia", "ena", "ette", "ina", "an", "en", "ric", "ton", "ley", "win", "ard", "ias", "o",
    "yn", "ira", "ella", "ius", "ock", "is", "elle", "ora", "um", "ix", "ane", "ias", "eth", "ow",
    "ry", "ie", "on", "us", "el", "ith", "ara", "ett", "ine", "ro", "ad", "ely",
]
LAST_HEADS = [
    "Ash", "Black", "Brom", "Cald", "Dun", "Elm", "Fair", "Gold", "Hart", "Kings", "Lang", "Mar",
    "North", "Pem", "Quar", "Red", "Stan", "Thorn", "Wolv", "Alder", "Birch", "Cob", "Draw", "East",
    "Fen", "Glen", "Holl", "Ivy", "Kel", "Lark", "Mill", "Nash", "Oak", "Pell", "Rook", "Salt",
    "Tall", "Under", "Vane", "West", "Yew", "Bram", "Crane", "Dal", "Frost", "Grey", "Heath",
    "Lock", "Moss", "Pine", "Quill", "Rush", "Swan", "Tide", "Win", "Ast", "Bell", "Corr", "Dov",
]
LAST_TAILS = [
    "bury", "field", "ford", "ham", "ley", "more", "ridge", "stead", "ton", "well", "wick", "worth",
    "cott", "dale", "hurst", "by", "er", "man", "son", "ner", "brook", "combe", "den", "gate",
    "holt", "lund", "mere", "ock", "shaw", "thwaite", "vale", "wood", "ington", "away", "ler",
    "ett", "ard", "ow", "ing", "ers",
]
DOMAIN_HEADS = ["north", "alder", "quill", "bex", "harl", "stone", "vale", "brook", "keld",
                "marr", "tarn", "fell", "orrin", "pell", "wyn", "cairn", "lumen", "tessel"]
DOMAIN_TAILS = ["gate", "mail", "on", "moor", "ridge", "point", "works", "field", "post", "line",
                "hold", "mark"]
TLDS = ["com", "net", "org", "co", "com", "com"]
PLACES = ["Harlowe", "Brindmoor", "Kestle Bay", "Port Ellin", "Ostrava Hill", "Calder Springs",
          "Wendle Fen", "Marrowgate", "Lindqvist Point", "Tolver Island", "New Ashby", "Fennick",
          "Silverbourne", "Quarry Hollow", "Dunmere", "Easterlow"]
ORGS = ["the board", "the foundation", "the trust", "the committee", "legal", "accounting",
        "the office", "the gallery", "the clinic", "the bank", "the school board", "the hangar",
        "the agency", "the firm", "the studio", "the council"]
THINGS = ["dinner", "meeting", "call", "transfer", "contract", "invoice", "flight", "reservation",
          "proposal", "statement", "renovation", "delivery", "agenda", "report", "itinerary",
          "payment", "schedule", "lease", "closing", "interview", "presentation", "review"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "tomorrow",
        "next week", "the weekend", "the first", "the fifteenth", "this afternoon", "tonight"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SUBJECTS = ["Re: {thing} on {day}", "{thing} update", "Fw: {thing}", "Re: Re: {thing}",
            "Quick question", "Following up", "Re: {place}", "Notes from {day}", "{thing} details",
            "Re: call with {first}", "Travel to {place}", "Re: {thing} for {first}"]

# Body templates. {first} {last} {full} {email} are name slots; the rest are generic fillers.
TEMPLATES = [
    "Please confirm with {first} that the {thing} on {day} is still on.",
    "{full} called this morning about the {thing} and asked you to call back.",
    "I spoke with {first} {last} yesterday and we agreed to move the {thing} to {day}.",
    "Can you send the {thing} to {email} before {day}?",
    "{first} will be in {place} until {day} and can meet after that.",
    "We met with {full} and {first2} at {place} to go over the {thing}.",
    "The {thing} was forwarded to {full} at {email} last night.",
    "Let me know if {first} needs anything else for the {thing}.",
    "Thanks for setting this up. {first} said the {thing} went well.",
    "I have copied {full} so that {org} has the latest version.",
    "{last} asked whether the {thing} could be signed by {day}.",
    "According to {first}, the {thing} for {place} has not been paid yet.",
    "Mr. {last} would like to bring {first2} to the {thing} on {day}.",
    "Ms. {last} confirmed the {thing} and will send it to {org} today.",
    "Could you check with {full} whether {place} works for the {thing}?",
    "The car will pick up {first} at the hotel and drive to {place}.",
    "I left a message for {first} {last} but have not heard back.",
    "Attached is the {thing} that {full} sent over this afternoon.",
    "{first} and {first2} are both flying in from {place} on {day}.",
    "We still need a signature from {last} before the {thing} can go out.",
    "Please do not share the {thing} with anyone outside {org}.",
    "{full} <{email}> is the best contact for the {thing}.",
    "Dr. {last} will review the {thing} and get back to {first} by {day}.",
    "There was a mix up with the {thing}, so {first} is rebooking it for {day}.",
    "Per our call, {org} will cover the {thing} and {first} will handle the rest.",
    "I am out of the office until {day}. For the {thing}, contact {email}.",
    "Can we push the {thing} with {full} to later in the week?",
    "{first} mentioned that {last2} may also want to join the {thing}.",
    "Good to see you in {place}. Say hello to {first} for me.",
    "The {thing} is on the calendar for {day} at {time} with {full}.",
    "Sorry for the delay. {first} only just sent me the {thing}.",
    "Your {thing} with {first} {last} has been moved to {time} on {day}.",
    "Let us talk about the {thing} when you are back from {place}.",
    "I will ask {first} to send the {thing} to {org} first thing {day}.",
    "Who is handling the {thing} now that {full} has left {org}?",
    "{full} wants to know if {first2} is coming to {place} as well.",
]
SIGNOFFS = ["Thanks,", "Best,", "Regards,", "Thank you,", "Cheers,", "Best regards,"]
TIMES = ["9:00", "10:30", "noon", "1:15", "2:00", "3:30", "4:45", "6:00", "7:30", "8 pm"]


@dataclass(frozen=True)
class Person:
    first: str
    last: str
    email: str

    @property
    def full(self) -> str:
        return f"{self.first} {self.last}"


def first_name(rng: random.Random) -> str:
    return rng.choice(FIRST_HEADS) + rng.choice(FIRST_TAILS)


def last_name(rng: random.Random) -> str:
    return rng.choice(LAST_HEADS) + rng.choice(LAST_TAILS)


def domain(rng: random.Random) -> str:
    return f"{rng.choice(DOMAIN_HEADS)}{rng.choice(DOMAIN_TAILS)}.{rng.choice(TLDS)}"


def email_for(first: str, last: str, rng: random.Random) -> str:
    f, l = first.lower(), last.lower()
    user = rng.choice([f"{f}.{l}", f"{f[0]}{l}", f"{f}{l[0]}", f"{f}_{l}", f"{l}.{f[0]}", f"{f}"])
    return f"{user}@{domain(rng)}"


def people(n: int, seed: int) -> list[Person]:
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        f, l = first_name(rng), last_name(rng)
        if (f, l) in seen:
            continue
        seen.add((f, l))
        out.append(Person(f, l, email_for(f, l, rng)))
    return out


def fill(template: str, rng: random.Random, cast: list[Person]) -> tuple[str, list[tuple[int, int, str]]]:
    """Fill a template. Returns the text and the name/email slots as (start, end, kind)."""
    p, q = rng.sample(cast, 2)
    values = {
        "first": (p.first, "first"), "last": (p.last, "last"), "full": (p.full, "full"),
        "email": (p.email, "email"), "first2": (q.first, "first"), "last2": (q.last, "last"),
        "thing": (rng.choice(THINGS), None), "day": (rng.choice(DAYS), None),
        "place": (rng.choice(PLACES), None), "org": (rng.choice(ORGS), None),
        "time": (rng.choice(TIMES), None),
    }
    # "{first} {last}" adjacent slots form one full-name slot
    template = template.replace("{first} {last}", "{full}")
    out, slots, pos = [], [], 0
    for m in re.finditer(r"\{(\w+)\}", template):
        out.append(template[pos:m.start()])
        start = sum(len(s) for s in out)
        text, kind = values[m.group(1)]
        out.append(text)
        if kind:
            slots.append((start, start + len(text), kind))
        pos = m.end()
    out.append(template[pos:])
    return "".join(out), slots


def date_line(rng: random.Random) -> str:
    return (f"{rng.choice(WDAYS)}, {rng.randint(1, 28):02d} {rng.choice(MONTHS)} {rng.randint(2001, 2019)} "
            f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d} +0000")


def vocabulary() -> list[str]:
    """Generic words that occur in the templates and fillers (distractors for 'word' spans)."""
    words = set()
    extra = WDAYS + MONTHS + TIMES + ["Hi", "Dear", "Hello", "Mr", "Ms", "Dr", "On", "wrote", "Re", "Fw"]
    for t in TEMPLATES + SUBJECTS + THINGS + DAYS + ORGS + PLACES + SIGNOFFS + extra:
        for w in re.sub(r"\{\w+\}", " ", t).split():
            w = w.strip(".,?:;<>")
            if w and w.isalpha():
                words.add(w)
    return sorted(words)
