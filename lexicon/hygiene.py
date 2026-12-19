"""Address and name hygiene for the lexicon build (OCR garbles, junk addresses, glued names).

The corpus has many OCR'd email headers. One very common address can appear in hundreds of
garbled spellings ("rn" read as "m", "c" as "e", a display name glued onto the local part, ...).
Each garble is paired with whatever display name stood next to it, so a garble can end up owned
by an unrelated person. The steps here run in lexicon.build before the address -> person step:

  A. junk_reason()            drop structurally broken addresses (mailto, quoted-printable '=',
                              glued domain text, illegal characters, unknown TLD, placeholders)
  B. canonical_domains()      map OCR look-alikes of the most frequent domains to that domain
  C. cluster_addresses()      map OCR garbles of a frequent address on the same domain to it;
                              garbles of a hub address at another domain are only flagged
  D. glued_name_token()       name tokens that contain address text ("...gmail", "...corn")
  E. skeleton()               OCR confusion skeleton, also used for person twins (build._ocr_suspects)

Everything here is pure (no I/O) so it can be unit-tested with synthetic strings.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# OCR confusion skeleton
# ---------------------------------------------------------------------------

# Letters OCR misreads as a pair are expanded to the pair ("m" -> "rn"), then single characters
# that OCR confuses are folded to one representative. Expanding (rather than contracting) keeps the
# result the same whatever order the confusions appear in ("c1aire" ~ "claire" ~ "daire").
_EXPAND = [("m", "rn"), ("w", "vv"), ("d", "cl")]
_SINGLE = str.maketrans({"1": "l", "i": "l", "|": "l", "!": "l", "0": "o", "y": "v", "c": "e"})


def skeleton(s: str) -> str:
    """Collapse characters OCR confuses into one representative ("jeevacation" ~ "jeeyacatlon").

    rn/m, cl/d, vv/w, 1/i/|/!/l, 0/o, y/v and c/e. Two strings with the same skeleton look alike on
    a scanned page. Use it only together with a frequency ratio (the rare form is the misreading)."""
    s = s.lower()
    for a, b in _EXPAND:
        s = s.replace(a, b)
    return s.translate(_SINGLE)


def lev(a: str, b: str, cap: int = 2) -> int:
    """Levenshtein distance, capped (returns cap + 1 when larger)."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return min(prev[-1], cap + 1)


# ---------------------------------------------------------------------------
# A. structural junk
# ---------------------------------------------------------------------------

CC_TLDS = set("""
ac ad ae af ag ai al am ao aq ar as at au aw ax az ba bb bd be bf bg bh bi bj bm bn bo br bs bt bw by bz
ca cc cd cf cg ch ci ck cl cm cn co cr cu cv cw cx cy cz de dj dk dm do dz ec ee eg er es et eu fi fj fk
fm fo fr ga gd ge gf gg gh gi gl gm gn gp gq gr gs gt gu gw gy hk hm hn hr ht hu id ie il im in io iq ir
is it je jm jo jp ke kg kh ki km kn kp kr kw ky kz la lb lc li lk lr ls lt lu lv ly ma mc md me mg mh mk
ml mm mn mo mp mq mr ms mt mu mv mw mx my mz na nc ne nf ng ni nl no np nr nu nz om pa pe pf pg ph pk pl
pm pn pr ps pt pw py qa re ro rs ru rw sa sb sc sd se sg sh si sk sl sm sn so sr ss st su sv sx sy sz tc
td tf tg th tj tk tl tm tn to tr tt tv tw tz ua ug uk us uy uz va vc ve vg vi vn vu wf ws ye yt za zm zw
""".split())
GENERIC_TLDS = set("""
com net org edu gov mil int info biz name pro aero coop museum mobi asia tel travel jobs cat post
app dev io ai online site club global law legal capital partners foundation agency group media news email
live life world tech store shop cloud page xyz art studio design solutions ventures fund finance
consulting health family love nyc london paris berlin tokyo miami vegas foo bank insurance press film
digital network systems company center institute international academy school university college
services management holdings investments properties realty estate house homes land city space today
community events energy works zone guru expert tips tools social team blog web website one top vip
""".split())
TLDS = CC_TLDS | GENERIC_TLDS

PLACEHOLDER_LOCALS = {"redacted", "removed", "withheld", "unknown", "none", "null", "email", "address",
                      "name", "xxx", "xxxx", "xxxxx", "user", "username", "someone", "anonymous", "noname"}
PLACEHOLDER_DOMAINS = {"example.com", "example.org", "example.net", "domain.com", "email.com.invalid",
                       "redacted.com", "invalid", "localhost", "test.com"}
_LOCAL_OK = re.compile(r"^[a-z0-9][a-z0-9._%+'\-]*$")
_LABEL_OK = re.compile(r"^[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?$")
# text that belongs to a domain or a URL, glued into the local part by OCR or by the header parser
_GLUED_LOCAL = re.compile(r"mailto|^m[a@][il1|]{2}t[o0]|https?|www\.|\.com|\.net|\.org|gmail|hotmail|yahoo\.|aol\.com|icloud")


def junk_reason(addr: str, check_tld: bool = True) -> str | None:
    """Why an (already lower-cased) address is structurally broken, or None if it looks sound.

    Reasons: 'empty', 'local_glued' (mailto / domain text in the local part), 'local_qp' ('='
    from quoted-printable), 'local_chars', 'domain', 'tld', 'placeholder'."""
    if not addr or addr.count("@") != 1:
        return "empty"
    local, dom = addr.split("@")
    if not local or not dom:
        return "empty"
    if _GLUED_LOCAL.search(local):
        return "local_glued"
    if "=" in local:
        return "local_qp"
    if not _LOCAL_OK.match(local) or ".." in local or local.endswith("."):
        return "local_chars"
    if local in PLACEHOLDER_LOCALS or dom in PLACEHOLDER_DOMAINS or dom.endswith(".invalid") \
            or re.fullmatch(r"x+|_+|-+", local):
        return "placeholder"
    labels = dom.split(".")
    if len(labels) < 2 or not all(_LABEL_OK.match(lb) for lb in labels) or len(dom) > 80:
        return "domain"
    # two domains run together by OCR ('gmail.comxjohnellgmail.com')
    if any(re.match(r"(?:com|con|corn)[a-z]{3,}", lb) for lb in labels[:-1]) or \
            (len(dom) > 20 and re.search(r"ma[il1t][il1t].*ma[il1t]l", dom)):
        return "domain"
    if check_tld and labels[-1] not in TLDS:
        return "tld"
    return None


# ---------------------------------------------------------------------------
# B. domain canonicalization
# ---------------------------------------------------------------------------

# real domains that look like a frequent one; never rewritten
REAL_LOOKALIKES = {
    "aon.com", "aol.co.uk", "gmx.com", "gmx.net", "gmx.de", "me.com", "mac.com", "msn.com", "att.net",
    "mail.com", "email.com", "live.com", "love.com", "yahoo.co.uk", "yahoo.fr", "yahoo.de", "yahoo.ca",
    "ymail.com", "rocketmail.com", "hotmail.co.uk", "hotmail.fr", "hotmail.de", "outlook.com", "gmail.co",
    "cox.net", "cs.com", "nyc.gov", "nyu.edu", "sec.gov", "state.gov", "usdoj.gov", "fbi.gov", "ic.fbi.gov",
    "bop.gov", "harvard.edu", "mit.edu", "yale.edu", "nbc.com", "cbs.com", "abc.com", "cnn.com", "wsj.com",
    "ft.com", "bbc.co.uk", "aim.com", "earthlink.net", "verizon.net", "comcast.net", "sbcglobal.net",
}
_COMISH = re.compile(r"^(?:c[o0]m.?|c[o0]rn.?|[ce][o0]m|c[o0]n|cm|om|c0m|corn|comn|coin)$")


def canonical_domains(counts: dict[str, int], top: int = 30, ratio: float = 200.0) -> dict[str, str]:
    """{domain: canonical domain} for OCR look-alikes of the most frequent domains.

    Roots are the `top` most frequent domains that are not themselves look-alikes of a more
    frequent root (garbles of a very common domain can be frequent too). A domain maps to a root
    when its skeleton is equal (root >= 5x more frequent), or when it (or its skeleton) is within
    Levenshtein 1 of a root whose first label has >= 4 chars and the root is >= `ratio` times
    more frequent. A 'label.<com garble>' ('corn', 'comj', 'cm', ...) maps to 'label.com' when that
    is at least as frequent. Domains in REAL_LOOKALIKES are never rewritten."""
    ranked = sorted(counts.items(), key=lambda x: -x[1])
    roots: list[str] = []
    sk_root: dict[str, list[str]] = defaultdict(list)

    def match(d: str, n: int) -> str | None:
        if d in REAL_LOOKALIKES:
            return None
        sd = skeleton(d)
        for t in sk_root.get(sd, []):
            if counts[t] >= 5 * n:
                return t
        for t in roots:
            if counts[t] < ratio * n:
                break
            if d == t or len(t.split(".")[0]) < 4:
                continue
            if lev(d, t, 1) <= 1 or lev(sd, skeleton(t), 1) <= 1:
                return t
        label, _, tld = d.rpartition(".")
        if label and tld != "com" and _COMISH.match(tld) and counts.get(label + ".com", 0) >= n:
            return label + ".com"
        return None

    out: dict[str, str] = {}
    for d, n in ranked[:top]:
        t = match(d, n)
        if t is None:
            roots.append(d)
            sk_root[skeleton(d)].append(d)
        else:
            out[d] = t
    for d, n in ranked[top:]:
        t = match(d, n)
        if t is not None:
            out[d] = out.get(t, t)
    return out


# ---------------------------------------------------------------------------
# C. OCR clusters of addresses
# ---------------------------------------------------------------------------

def _local_match(loc: str, sl: str, hub: str, sh: str) -> str | None:
    """How local part `loc` (skeleton sl) is an OCR form of `hub` (skeleton sh), or None."""
    if loc == hub:
        return None
    if sl == sh:
        return "skeleton"
    if len(sl) > len(sh) and sh in sl:
        return "glued"
    if len(loc) >= 6 and lev(loc, hub) <= 2:
        return "lev"
    return None


def _near_domain(a: str, b: str) -> bool:
    """Domains an OCR pass could have produced from each other (gmad.com ~ gmail.com)."""
    if a == b or lev(a, b, 3) <= 3 or lev(skeleton(a), skeleton(b), 2) <= 2:
        return True
    return len(b.split(".")[0]) >= 4 and a.endswith(b)  # name glued on: 'xyzgmail.com'



def cluster_addresses(counts: dict[str, int], lev_ratio: float = 20.0, skel_ratio: float = 10.0,
                      glue_ratio: float = 50.0, hub_min: int = 200
                      ) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Find OCR garbles among addresses (domains already canonical).

    Returns (merge, flag), both {address: (canonical address, rule)}.

    merge (strong; the caller rewrites the address to the canonical one):
      same domain   the local part has the same skeleton as a >= skel_ratio x more frequent local
                    part ('skeleton'), is within Levenshtein <= 2 of a >= lev_ratio x more frequent
                    one (local part >= 6 chars, 'lev'), or contains the skeleton of a >= glue_ratio x
                    more frequent local part (>= 6 chars) with characters glued on ('glued');
      near domain   a hub address (seen >= hub_min times, >= glue_ratio x more often) whose domain
                    is within Levenshtein 3 of this one ('jeevac@gmad.com' -> the gmail.com hub) and
                    whose local part matches by the same skeleton / glued / Levenshtein rules
                    ('near_<rule>').
    flag (weak; the caller must not let these create a different owner):
      far domain    an unrelated domain, but the local part is a garble of a hub local part
                    (>= 8 chars, seen >= hub_min times over all its addresses): same skeleton but
                    not the exact hub local part, or the hub skeleton with glued characters that are
                    not separated by '.', '_' or '-' (first.hub@ is a real pattern)
                    ('xdomain_skeleton', 'xdomain_glued'). An exact hub local part at another
                    domain is left alone: it may be a real alias.
    Chains are followed to the most frequent root."""
    sk = {a: skeleton(a.partition("@")[0]) for a in counts}
    by_dom: dict[str, list[str]] = defaultdict(list)
    for a in sorted(counts, key=lambda x: -counts[x]):
        by_dom[a.partition("@")[2]].append(a)
    merge: dict[str, tuple[str, str]] = {}
    for dom, addrs in by_dom.items():
        if len(addrs) < 2:
            continue
        by_sk: dict[str, list[str]] = defaultdict(list)
        for a in addrs:
            by_sk[sk[a]].append(a)
        hubs = [a for a in addrs if counts[a] >= glue_ratio and len(a.partition("@")[0]) >= 6]
        for a in addrs:
            n, loc = max(counts[a], 1), a.partition("@")[0]
            hit = None
            for o in by_sk[sk[a]]:  # most frequent first
                if o != a and counts[o] >= skel_ratio * n:
                    hit = (o, "skeleton")
                    break
            if hit is None and len(loc) >= 6:
                for o in addrs:
                    if counts[o] < lev_ratio * n:
                        break
                    if o != a and lev(loc, o.partition("@")[0]) <= 2:
                        hit = (o, "lev")
                        break
            if hit is None:
                for o in hubs:
                    if counts[o] < glue_ratio * n:
                        break
                    if o != a and len(sk[a]) > len(sk[o]) and sk[o] in sk[a]:
                        hit = (o, "glued")
                        break
            if hit is not None:
                merge[a] = hit
    # near domain: garbled domain and an OCR form of a hub's local part
    hubs = [a for a in sorted(counts, key=lambda x: -counts[x])
            if counts[a] >= hub_min and len(a.partition("@")[0]) >= 6]
    for a, n in counts.items():
        if a in merge:
            continue
        loc, _, dom = a.partition("@")
        for h in hubs:
            if counts[h] < glue_ratio * max(n, 1):
                break
            hl, _, hd = h.partition("@")
            if h == a or hd == dom or h in merge:
                continue
            rule = _local_match(loc, sk[a], hl, sk[h]) or ("skeleton" if loc == hl else None)
            if rule and _near_domain(dom, hd):
                merge[a] = (h, "near_" + rule)
                break
    # follow chains to the root
    for a in list(merge):
        seen = {a}
        t, rule = merge[a]
        while t in merge and t not in seen:
            seen.add(t)
            t = merge[t][0]
        merge[a] = (t, rule)
    # far domain: flag only
    loc_tot: Counter = Counter()
    hub_addr: dict[str, str] = {}
    for a, n in counts.items():
        if a in merge:
            continue
        loc = a.partition("@")[0]
        loc_tot[loc] += n
        if loc not in hub_addr or n > counts[hub_addr[loc]]:
            hub_addr[loc] = a
    xhubs = [(h, skeleton(h), m) for h, m in loc_tot.most_common() if m >= hub_min and len(h) >= 8]
    flag: dict[str, tuple[str, str]] = {}
    for a, n in counts.items():
        if a in merge:
            continue
        loc, _, dom = a.partition("@")
        for h, sh, m in xhubs:
            if m < glue_ratio * max(n, 1):
                break
            if hub_addr[h].endswith("@" + dom):
                continue
            rule = _local_match(loc, sk[a], h, sh)
            if rule == "glued":
                i = sk[a].find(sh)  # residuals in skeleton space (separators are unchanged there)
                before, after = sk[a][:i], sk[a][i + len(sh):]
                if (before and before[-1] in "._-") or (after and after[0] in "._-") \
                        or len(loc) - len(h) < 2:
                    rule = None  # first.hub@, hubm@ (initial): real address patterns
            if rule in ("skeleton", "glued"):
                flag[a] = (hub_addr[h], "xdomain_" + rule)
                break
    return merge, flag


# ---------------------------------------------------------------------------
# D. glued display names
# ---------------------------------------------------------------------------

_GLUE_TOKEN = re.compile(r"mailto|m[a@][il1]{2}t[o0]|[gq]ma[il1t]{2}|[ft]tmail|hotmail|yahoo|icloud|vacation|outlook"
                         r"|ma[il1t]{2}c[o0]m|http|www|\.com|\.net|\Bcorn$", re.I)


def glued_name_token(tok: str, hubs: frozenset[str] = frozenset()) -> bool:
    """A name token that carries address text: 'Xgmail', 'Smithcorn', or a token that contains a
    frequent address local part plus extra letters (hubs: lower-case local parts, >= 8 chars).
    A token that merely EQUALS a frequent local part is not rejected (it can be a real first name)."""
    if _GLUE_TOKEN.search(tok):
        return True
    t = tok.lower()
    return any(len(t) > len(h) and h in t for h in hubs)


# ---------------------------------------------------------------------------
# Quality report helpers (counts only)
# ---------------------------------------------------------------------------

def garble_family(locals_: list[str], hub_local: str) -> list[int]:
    """Indexes of local parts that belong to the OCR family of hub_local (skeleton equal,
    Levenshtein <= 2, or the hub skeleton (>= 8 chars) contained in theirs)."""
    sh = skeleton(hub_local)
    out = []
    for i, loc in enumerate(locals_):
        sl = skeleton(loc)
        if sl == sh or (len(sh) >= 8 and sh in sl) or (len(loc) >= 6 and lev(loc, hub_local) <= 2):
            out.append(i)
    return out


def wrong_owner_garbles(emails: list[tuple[str, str, int]], ratio: float = 20.0) -> int:
    """Count addresses whose local part is an OCR near-copy (same skeleton but a different spelling,
    any domain; or Levenshtein <= 2 on the same domain) of a >= ratio x more frequent address owned
    by a different person.
    emails: (address, owner key, count)."""
    by_sk: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    by_dom: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for a, k, n in emails:
        loc, _, dom = a.partition("@")
        by_sk[skeleton(loc)].append((a, k, n))
        by_dom[dom].append((loc, k, n))
    for v in by_dom.values():
        v.sort(key=lambda x: -x[2])
    bad = 0
    for a, k, n in emails:
        loc, _, dom = a.partition("@")
        hit = any(o.partition("@")[0] != loc and ko != k and m >= ratio * max(n, 1)
                  for o, ko, m in by_sk[skeleton(loc)])
        if not hit and len(loc) >= 6:
            for o, ko, m in by_dom[dom]:
                if m < ratio * max(n, 1):
                    break
                if o != loc and ko != k and lev(loc, o) <= 2:
                    hit = True
                    break
        bad += hit
    return bad
