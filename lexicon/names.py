"""Name normalization, parsing and variant generation.

Everything that decides "is this string a person name" and "which person_key
does it belong to" lives here, so other packages (context/, compare/) can import
the same rules. See lexicon/README.md for the person_key contract.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .hygiene import glued_name_token

# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "})


def fold(s: str) -> str:
    """Unicode -> ASCII-ish: strip accents, normalize quotes and spaces."""
    s = s.translate(_QUOTES)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def slug(s: str) -> str:
    """Lowercase ASCII slug: letters and digits, every other run -> '-'.

    Apostrophes are dropped rather than turned into separators (O'Brien -> obrien).
    """
    s = fold(s).lower().replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def person_key(first: str, last: str) -> str:
    """Stable person key: slug(first) + '-' + slug(last).

    first = first given name as written in its most common full form (nicknames
    are mapped to their formal form only when that formal form is attested for
    the same surname, see build.py). last = surname including particles
    ('de Vries' -> 'de-vries') and hyphenated parts. Middle names, initials,
    suffixes (Jr., Esq.) and parenthetical affiliations are NOT part of the key.
    """
    return f"{slug(first)}-{slug(last)}"


def variant_key(s: str) -> str:
    """Lookup key for a surface string: folded, casefolded, single-spaced."""
    s = fold(s).casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------------------------------------------------------------------
# Lexical resources
# ---------------------------------------------------------------------------

PARTICLES = {"de", "da", "das", "do", "dos", "van", "von", "der", "den", "del", "della", "di", "du",
             "la", "le", "bin", "ibn", "al", "el", "ten", "ter", "st", "st."}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "esq", "md", "phd", "cpa", "jd", "mba", "dds", "rn", "llm", "cfa"}
HONORIFICS = ["Mr", "Mrs", "Ms", "Miss", "Mx", "Dr", "Prof", "Professor", "Judge", "Justice", "Senator", "Sen",
              "Rep", "Representative", "Gov", "Governor", "President", "Detective", "Det", "Agent", "SA", "SSA",
              "Officer", "Sgt", "Sergeant", "Lt", "Lieutenant", "Captain", "Capt", "Hon", "Honorable", "Sir",
              "Dame", "Lady", "Lord", "Prince", "Princess", "Rabbi", "Father", "Rev", "Reverend", "Ambassador",
              "Secretary", "Chief", "Inspector", "Counselor", "Attorney", "AUSA"]

# Tokens that mark a string as an organization, a placeholder, or a non-person.
NON_NAME_WORDS = {
    # placeholders / redaction / OCR boilerplate
    "redacted", "unknown", "recipient", "recipients", "undisclosed", "multiple", "unnamed", "blacked", "withheld",
    "empty", "none", "null", "n/a", "na", "various", "sender", "user", "users", "anonymous", "deleted", "omitted",
    "illegible", "entries", "address", "addresses", "email", "e-mail", "mail", "mailer", "daemon", "postmaster",
    "noreply", "no-reply", "reply", "admin", "administrator", "webmaster", "subject", "sent", "from", "cc", "bcc",
    "to", "date", "re", "fw", "fwd", "attachments", "attachment", "page", "exhibit", "case", "doc", "document",
    # organizations / services
    "inc", "llc", "ltd", "llp", "lp", "plc", "corp", "corporation", "company", "co", "group", "team", "staff",
    "news", "newsletter", "alerts", "alert", "calendar", "calends", "updates", "update", "support", "service",
    "services", "hotel", "hotels", "resort", "resorts", "bank", "capital", "partners", "foundation", "university",
    "college", "school", "institute", "airlines", "airways", "air", "aviation", "travel", "reservations",
    "reservation", "customer", "customers", "info", "information", "club", "magazine", "store", "shop", "online",
    "office", "offices", "department", "dept", "court", "clerk", "chambers", "usanys", "usafls", "fbi", "nypd",
    "oga", "doj", "bop", "mcc", "management", "investments", "investment", "holdings", "trust", "fund", "funds",
    "securities", "advisors", "advisers", "consulting", "associates", "media", "communications", "digital",
    "global", "international", "america", "american", "national", "society", "council", "committee", "board",
    "network", "systems", "solutions", "technologies", "technology", "labs", "lab", "studio", "studios", "museum",
    "gallery", "center", "centre", "hospital", "clinic", "medical", "health", "insurance", "realty", "properties",
    "property", "estate", "estates", "airport", "flight", "flights", "jet", "jets", "yacht", "marina", "restaurant",
    "cafe", "bar", "wine", "times", "journal", "daily", "weekly", "review", "press", "books", "publishing",
    "amazon", "google", "apple", "microsoft", "facebook", "linkedin", "twitter", "youtube", "paypal", "ebay",
    "uber", "netflix", "yahoo", "gmail", "hotmail", "aol", "icloud", "verizon", "att", "comcast", "fedex", "ups",
    "dhl", "usps", "delta", "united", "jetblue", "marriott", "hyatt", "sheraton", "westin", "four",
    "seasons", "ritz", "mandarin", "oriental", "peninsula", "hermes", "chanel", "gucci", "prada",
    "account", "accounts", "billing", "payments", "payment", "sales", "marketing", "orders", "order", "shipping",
    "delivery", "confirmation", "notification", "notifications", "digest", "weekly", "monthly", "events", "event",
    "tickets", "ticket", "membership", "members", "member", "subscription", "unsubscribe", "promotions", "deals",
    "offers", "rewards", "points", "miles", "mileageplus", "skymiles", "concierge", "desk", "helpdesk", "help",
    "contact", "contacts", "feedback", "hr", "it", "legal", "compliance", "operations", "ops", "accounting",
    "finance", "treasury", "trading", "desk", "research", "investor", "relations", "pr", "editor", "editors",
    "and", "&", "or", "the", "of", "for", "your", "our", "my", "via", "on", "behalf", "at", "in", "by", "with",
    "et", "al", "dear", "hi", "hello", "thanks", "regards", "best", "sincerely", "cheers", 
    "new", "palm", "beach", "florida", "island", "islands", "virgin", "st", "street",
    "avenue", "road", "mobile", "phone", "iphone", "ipad", "blackberry", "fax", "tel", "cell", "home", "work",
    "wife", "husband", "mom", "dad", "mother", "father", "brother", "sister", "son", "daughter", "assistant",
    "secretary", "receptionist", "pilot", "chef", "nanny", "housekeeper", "manager",
    "director", "president", "ceo", "cfo", "coo", "vp", "chairman", "chair", "esquire",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "july", "september", "october", "november",
    "december", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "officer", "division", "general", "special", "district", "southern", "northern", "eastern", "western",
    "federal", "state", "county", "city", "police", "bureau", "prison", "correctional", "detention",
    "metropolitan", "unit", "task", "force", "people", "says", "said", "states", "government", "plaintiff",
    "plaintiffs", "defendant", "defendants", "victim", "victims", "doe", "minor", "witness", "honor",
    "mailto", "http", "https", "www", "com", "fci", "mdc", "usp", "maison",
    "pm", "am", "est", "edt", "pst", "gmt", "utc", "usa", "us", "uk", "ny", "nyc", "fl", "ca", "dc", "tx",
}

# Formal first name -> nicknames (extends reference/unredact/scripts/build_associates.py).
NICKNAMES: dict[str, list[str]] = {
    "jeffrey": ["jeff"], "jeffery": ["jeff"], "geoffrey": ["geoff", "jeff"],
    "william": ["bill", "will", "willy", "billy", "liam"], "richard": ["rick", "dick", "rich", "richie", "ricky"],
    "robert": ["rob", "bob", "bobby", "robbie", "bert"], "james": ["jim", "jimmy", "jamie"],
    "michael": ["mike", "mikey", "mick"], "joseph": ["joe", "joey"], "thomas": ["tom", "tommy"],
    "charles": ["charlie", "chuck", "chas"], "christopher": ["chris", "topher"], "daniel": ["dan", "danny"],
    "matthew": ["matt"], "anthony": ["tony"], "donald": ["don", "donny"], "steven": ["steve"],
    "stephen": ["steve"], "edward": ["ed", "eddie", "ted", "ned"], "benjamin": ["ben", "benny"],
    "samuel": ["sam", "sammy"], "alexander": ["alex", "sasha", "xander"], "nicholas": ["nick", "nicky"],
    "jonathan": ["jon", "jonny"], "timothy": ["tim", "timmy"], "andrew": ["andy", "drew"],
    "lawrence": ["larry"], "laurence": ["larry"], "raymond": ["ray"], "gerald": ["gerry", "jerry"],
    "kenneth": ["ken", "kenny"], "elizabeth": ["liz", "beth", "lizzy", "betty", "eliza"],
    "katherine": ["kate", "kathy", "katie", "kat"], "catherine": ["kate", "cathy", "katie", "cat"],
    "kathleen": ["kathy", "kate"], "margaret": ["maggie", "meg", "peggy"], "jennifer": ["jen", "jenny"],
    "patricia": ["pat", "patty", "trish"], "virginia": ["ginny", "ginnie"], "victoria": ["vicky", "tori"],
    "deborah": ["deb", "debbie"], "dorothy": ["dot", "dotty"], "suzanne": ["sue", "suzy"],
    "susan": ["sue", "susie", "suzy"], "alexandra": ["alex", "sasha", "lexi"], "gregory": ["greg"],
    "jacob": ["jake"], "joshua": ["josh"], "leonard": ["leon", "len", "lenny"], "leon": ["lee"],
    "frederick": ["fred", "freddie"], "peter": ["pete"], "philip": ["phil"], "phillip": ["phil"],
    "ronald": ["ron", "ronnie"], "douglas": ["doug"], "nathaniel": ["nate", "nat"], "nathan": ["nate"],
    "zachary": ["zach", "zack"], "harold": ["harry", "hal"], "henry": ["hank", "harry"],
    "walter": ["walt"], "theodore": ["ted", "teddy", "theo"], "vincent": ["vince", "vinny"],
    "eugene": ["gene"], "francis": ["frank"], "franklin": ["frank"], "gabriel": ["gabe"],
    "jessica": ["jess", "jessie"], "rebecca": ["becky", "becca"], "christina": ["chris", "tina"],
    "christine": ["chris", "tina"], "barbara": ["barb", "babs"], "pamela": ["pam"], "sandra": ["sandy"],
    "cynthia": ["cindy"], "kimberly": ["kim"], "melissa": ["missy", "mel"], "melanie": ["mel"],
    "nadia": ["nada"], "natalia": ["natasha", "natalie"], "natalya": ["natasha"], "rosalind": ["roz"],
    "abigail": ["abby"], "allison": ["ally"], "amanda": ["mandy"], "samantha": ["sam"],
    "stephanie": ["steph"], "valerie": ["val"], "ghislaine": ["g"],
    "mortimer": ["mort"], "leslie": ["les"], "lesley": ["les"], "marvin": ["marv"],
    "reid": [], "boris": [], "darren": [],
}
NICK2FORMAL: dict[str, set[str]] = {}
for _formal, _nicks in NICKNAMES.items():
    for _n in _nicks:
        if len(_n) >= 2:
            NICK2FORMAL.setdefault(_n, set()).add(_formal)

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+'\-=]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
_BAD_CHARS = re.compile(r"[\u2588\u2593\u2592\u2591\ufffd_#$%*=/\\|{}<>\[\]0-9@:;!?\"]")
_PAREN = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_TOKEN_OK = re.compile(r"^(?:[A-Za-z][A-Za-z'\-]*\.?|[A-Za-z]\.)$")
_INITIAL = re.compile(r"^[A-Za-z]\.?$")
_BAD_INNER_CAPS = re.compile(r"[a-z][A-Z]|^[A-Z]{2}[a-z]")
_OK_INNER_CAPS = re.compile(r"^(?:Mc|Mac|De|Di|Da|Du|La|Le|Van|Von|St|O'|D'|Fitz)[A-Z][a-z'\-]+$")


def _case(tok: str) -> str:
    """Title-case tokens written all upper or all lower; keep mixed case (DeMarco, McCain)."""
    if tok.isupper() or tok.islower():
        parts = re.split(r"([\-'])", tok.lower())
        out = "".join(p[:1].upper() + p[1:] if p not in "-'" else p for p in parts)
        if out.startswith("Mc") and len(out) > 2:
            out = "Mc" + out[2].upper() + out[3:]
        return out
    return tok


@dataclass
class ParsedName:
    first: str
    last: str
    middle: list[str] = field(default_factory=list)
    suffix: str = ""
    form: str = "first_last"  # first_last | last_first | initial_last | first_initial | upper
    first_is_initial: bool = False
    last_is_initial: bool = False

    @property
    def is_full(self) -> bool:
        return not self.first_is_initial and not self.last_is_initial

    @property
    def key(self) -> str:
        return person_key(self.first, self.last)

    @property
    def display(self) -> str:
        return " ".join([self.first, *self.middle, self.last])


def clean_display(s: str) -> str:
    s = fold(s or "")
    s = _PAREN.sub(" ", s)
    s = s.replace('"', " ").replace("'", "'")
    s = re.sub(r"\s+", " ", s).strip(" ,.;:-'*|<>")
    return s


def parse_person_name(raw: str, reject_glued: bool = True) -> ParsedName | None:
    """Parse a display string into a person name, or None if it does not look like one.

    Accepts "First [Middle..] Last", "Last, First [M.]", "FIRST LAST", "first last",
    "F. Last" (first_is_initial) and "First L." (last_is_initial). Names with address text glued
    into a token ("Pellgmailcom") are rejected unless reject_glued is False.
    """
    if not raw:
        return None
    s = clean_display(raw)
    if not s or len(s) > 60 or _BAD_CHARS.search(s):
        return None
    form = "first_last"
    upper = s.isupper()
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        # strip trailing suffixes written after a comma ("Smith, Jr.", "Lindqvist, Esq.")
        while len(parts) > 1 and parts[-1].lower().rstrip(".") in SUFFIXES:
            parts.pop()
        if len(parts) == 2 and len(parts[0].split()) <= 3 and 1 <= len(parts[1].split()) <= 3:
            s = parts[1] + " " + parts[0]
            form = "last_first"
        elif len(parts) == 1:
            s = parts[0]
        else:
            return None
    toks = s.split()
    while toks and toks[-1].lower().rstrip(".") in SUFFIXES:
        toks.pop()
    suffix = ""
    if not 2 <= len(toks) <= 5:
        return None
    if not all(_TOKEN_OK.match(t) for t in toks):
        return None
    if any(t.lower().rstrip(".") in NON_NAME_WORDS and t.lower() not in PARTICLES for t in toks):
        return None
    if reject_glued and any(glued_name_token(t) for t in toks):
        return None  # address text glued into the name by OCR ("Pellgmailcom")
    # last name: final token plus preceding lowercase particles
    i = len(toks) - 1
    last_toks = [toks[i]]
    while i - 1 >= 1 and toks[i - 1].lower() in PARTICLES:
        i -= 1
        last_toks.insert(0, toks[i])
    first = toks[0]
    middle = toks[1:i]
    first_is_initial = bool(_INITIAL.match(first))
    last_is_initial = len(last_toks) == 1 and bool(_INITIAL.match(last_toks[0]))
    if first_is_initial and last_is_initial:
        return None
    if first.lower() in PARTICLES:
        return None
    if any(_BAD_INNER_CAPS.search(t) and not _OK_INNER_CAPS.match(t) for t in toks):
        return None  # OCR-mangled case like "BrenqI", "ICafkr"
    if any(len(t.rstrip(".")) > 1 and t.rstrip(".").isalpha() and not re.search(r"[aeiouy]", t.lower())
           for t in [first] + last_toks):
        return None  # no vowel: OCR garbage like "Xvcz"
    first = first[0].upper() + "." if first_is_initial else _case(first.rstrip("."))
    last_toks = [t if t.lower() in PARTICLES and j < len(last_toks) - 1 else _case(t.rstrip("."))
                 for j, t in enumerate(last_toks)]
    if last_is_initial:
        last_toks = [last_toks[0][0].upper() + "."]
    middle = [m[0].upper() + "." if _INITIAL.match(m) else _case(m.rstrip(".")) for m in middle]
    last = " ".join(last_toks)
    if not first_is_initial and len(first) < 2:
        return None
    if upper:
        form = "upper" if form == "first_last" else form
    if first_is_initial:
        form = "initial_last"
    elif last_is_initial:
        form = "first_initial"
    return ParsedName(first=first, last=last, middle=middle, suffix=suffix, form=form,
                      first_is_initial=first_is_initial, last_is_initial=last_is_initial)


_ANGLE = re.compile(r"^(?P<name>.*?)[\s]*[<\[(]\s*(?P<addr>[^<>\[\]()]*@[^<>\[\]()]*)\s*[>\])]?\s*$")


def parse_participant(s: str) -> tuple[str, str]:
    """Split a header participant into (display_name, email_address). Either may be ''."""
    if not s:
        return "", ""
    s = s.strip().strip('"').strip()
    m = _ANGLE.match(s)
    if m:
        name, addr = m.group("name"), m.group("addr")
    else:
        em = EMAIL_RE.search(s)
        if em and len(s.replace(em.group(0), "").strip(" <>[]()\"'")) == 0:
            return "", em.group(0).lower()
        name, addr = s, ""
    em = EMAIL_RE.search(addr or "")
    addr = em.group(0).lower().strip(".") if em else ""
    name = re.sub(r"<[^>@]*>?", " ", name).strip().strip('"').strip("'").strip()
    if name and EMAIL_RE.fullmatch(name.strip("<> ")):
        if not addr:
            addr = name.strip("<> ").lower()
        name = ""
    return name, addr


def split_header_value(v: str) -> list[str]:
    """Split a From/To/Cc header value into participants.

    ';' always separates. ',' separates unless the value is a single 'Last, First'.
    Commas inside <...> or quotes are protected.
    """
    v = (v or "").strip().strip("|").strip()
    v = re.sub(r"\*\*", "", v)
    if not v:
        return []
    # protect commas in angle brackets / quotes
    prot = re.sub(r"<[^>]*>|\"[^\"]*\"", lambda m: m.group(0).replace(",", "\x00"), v)
    out: list[str] = []
    for chunk in re.split(r"[;|]", prot):
        chunk = chunk.strip()
        if not chunk:
            continue
        pieces = [p.strip() for p in chunk.split(",") if p.strip()]
        # "Last, First" or "Last, First M." pairs: two pieces, neither containing a space-separated full name
        i = 0
        while i < len(pieces):
            p = pieces[i]
            if (i + 1 < len(pieces) and "@" not in p and "@" not in pieces[i + 1]
                    and len(p.split()) == 1 and 1 <= len(pieces[i + 1].split()) <= 2
                    and pieces[i + 1].split()[0].lower().rstrip(".") not in SUFFIXES
                    and "<" not in p):
                out.append(p + ", " + pieces[i + 1])
                i += 2
                continue
            out.append(p)
            i += 1
    return [o.replace("\x00", ",") for o in out]


# ---------------------------------------------------------------------------
# Variant generation
# ---------------------------------------------------------------------------

def generate_variants(first: str, last: str, middle: list[str] | None = None) -> list[tuple[str, str]]:
    """Generated surface variants for one person: list of (text, kind)."""
    v: list[tuple[str, str]] = []
    full = f"{first} {last}"
    v.append((full, "full"))
    v.append((last, "last"))
    v.append((first, "first"))
    v.append((f"{last}, {first}", "last_first"))
    v.append((f"{first[0]}. {last}", "initial_last"))
    v.append((f"{first[0]} {last}", "initial_last"))
    v.append((f"{first} {last[0]}.", "first_initial"))
    if middle:
        mids = [m for m in middle if m]
        if mids:
            mid = " ".join(mids)
            v.append((f"{first} {mid} {last}", "full_middle"))
            v.append((f"{last}, {first} {mids[0][0]}.", "last_first"))
            v.append((f"{first} {mids[0][0]}. {last}", "full_middle"))
    return v


def nickname_variants(first: str, last: str) -> list[tuple[str, str]]:
    out = []
    for nick in NICKNAMES.get(first.lower(), []):
        if len(nick) < 2:
            continue
        n = nick.capitalize()
        out.append((n, "nickname"))
        out.append((f"{n} {last}", "nickname_full"))
    return out


def email_local_parts(first: str, last: str) -> list[str]:
    f, l = slug(first).replace("-", ""), slug(last).replace("-", "")
    if not f or not l:
        return []
    return [f"{f}.{l}", f"{f[0]}{l}", f"{f}{l}", f"{f}_{l}", f"{f}{l[0]}", f"{f[0]}.{l}", f"{l}{f[0]}",
            f"{l}.{f}", f"{f}-{l}", f]
