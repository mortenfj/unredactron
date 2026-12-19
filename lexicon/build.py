"""Build the corpus person lexicon.

    uv run python -m lexicon.build            # full build (needs documents-full shards, ~470 MB cached)
    uv run python -m lexicon.build --no-docs  # metadata only: people, imessage, email headers

Outputs (data/lexicon/):
    persons.parquet           one row per person_key (victim-context persons removed)
    variants.parquet          one row per (person_key, variant) with attestation and statistics
    mentions.parquet          attributed mentions (person_key, variant_key, source, role, thread, batch, date, n)
    text_occurrences.parquet  per-document hits of multi-token variants in document text
    person_db.json            reference unredact person-database schema
    excluded_persons.parquet  victim-context persons: person_hash + counts only, no name strings
    build_stats.json          counts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from . import extract
from .hygiene import canonical_domains, cluster_addresses, glued_name_token, junk_reason, skeleton
from .names import (NICK2FORMAL, ParsedName, email_local_parts, generate_variants, nickname_variants,
                    parse_participant, parse_person_name, person_key, slug, split_header_value, variant_key)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "lexicon"

# kinds that identify one person (used for victim-context aggregation and person_db "full" style entries)
SPECIFIC_KINDS = {"full", "full_middle", "last_first", "upper_full", "nickname_full", "initial_last",
                  "first_initial", "email", "display_alias"}


def person_hash(key: str) -> str:
    """Opaque id used in the exclusion list (sha1 of person_key, 16 hex chars)."""
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. mentions -> participants
# ---------------------------------------------------------------------------

def explode_participants(m: pd.DataFrame) -> pd.DataFrame:
    """Split header values into single participants and separate display name / address."""
    hdr = m["source"].isin(["doc_header", "email_header"])
    rows = m[hdr].copy()
    uniq = rows["raw"].drop_duplicates()
    split_map = {r: split_header_value(r) if ("," in r or ";" in r or "|" in r) else [r] for r in uniq}
    rows["part"] = rows["raw"].map(split_map)
    rows = rows.explode("part").dropna(subset=["part"])
    pmap = {p: parse_participant(p) for p in rows["part"].drop_duplicates()}
    rows["display"] = rows["part"].map(lambda p: pmap[p][0])
    rows["address"] = rows["part"].map(lambda p: pmap[p][1])
    rows = rows.drop(columns=["part"])
    other = m[~hdr].copy()
    other["display"] = other["raw"].str.replace(r"['\u2019]s$", "", regex=True)
    return pd.concat([rows, other], ignore_index=True)


# ---------------------------------------------------------------------------
# 1b. address hygiene (lexicon/hygiene.py): junk, domain look-alikes, OCR garble clusters
# ---------------------------------------------------------------------------

GLUE_HUB_MIN = 200   # a local part seen this often (all domains) is a "hub" for glued-name checks


def clean_addresses(m: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rewrite m['address'] in place of OCR garbles, before any address -> person step.

    A. structurally broken addresses -> '' (the display name is kept)
    B. look-alikes of the most frequent domains -> that domain; then unknown TLDs -> ''
    C. same-domain / near-domain OCR garbles -> their canonical address (pairings merge into it)
    Returns (m, info): info['flag'] holds far-domain garbles of hub addresses {addr: (hub, rule)},
    info['hubs'] the hub local parts (for glued display names), info['stats'] counts only."""
    has = m["address"] != ""
    counts = m.loc[has].groupby("address")["n"].sum()
    reason = {a: junk_reason(a, check_tld=False) for a in counts.index}
    dom_n: Counter = Counter()
    for a, n in counts.items():
        if reason[a] is None:
            dom_n[a.split("@")[1]] += int(n)
    cmap = canonical_domains(dom_n)
    rewrite: dict[str, str] = {}
    for a in counts.index:
        if reason[a] is not None:
            rewrite[a] = ""
            continue
        loc, dom = a.split("@")
        a2 = f"{loc}@{cmap.get(dom, dom)}"
        reason[a] = junk_reason(a2)
        rewrite[a] = "" if reason[a] else a2
    c2: Counter = Counter()
    for a, n in counts.items():
        if rewrite[a]:
            c2[rewrite[a]] += int(n)
    merge, flag = cluster_addresses(dict(c2))
    final = {a: (merge[a2][0] if a2 in merge else a2) for a, a2 in rewrite.items()}
    m.loc[has, "address"] = m.loc[has, "address"].map(final)
    loc_n: Counter = Counter()
    for a, n in c2.items():
        if a not in merge:
            loc_n[a.split("@")[0]] += n
    hubs = frozenset(l for l, n in loc_n.items() if n >= GLUE_HUB_MIN and len(l) >= 8)
    junk = Counter(r for r in reason.values() if r)
    junk_occ = Counter()
    for a, n in counts.items():
        if reason[a]:
            junk_occ[reason[a]] += int(n)
    stats = {
        "addresses_in": int(len(counts)),
        "junk_dropped": dict(junk), "junk_dropped_occurrences": dict(junk_occ),
        "domains_canonicalized": int(len(cmap)),
        "addresses_domain_canonicalized": int(sum(1 for a in counts.index if not reason[a]
                                                  and a.split("@")[1] in cmap)),
        "garbles_merged": dict(Counter(r for _, r in merge.values())),
        "garble_clusters": int(len({t for t, _ in merge.values()})),
        "far_domain_flagged": dict(Counter(r for _, r in flag.values())),
        "glue_hubs": int(len(hubs)),
        "addresses_out": int(len(set(final.values()) - {""})),
    }
    return m, {"flag": flag, "hubs": hubs, "stats": stats}


def _local_names_owner(addr: str, key: str) -> bool:
    """The local part contains a name part (>= 3 chars) of the person key."""
    loc = re.sub(r"[^a-z]", "", addr.split("@")[0])
    return any(len(t) >= 3 and t in loc for t in key.split("-"))


# ---------------------------------------------------------------------------
# 2. resolve displays/addresses to person keys
# ---------------------------------------------------------------------------

def resolve(m: pd.DataFrame, hygiene: dict | None = None) -> tuple[pd.DataFrame, dict]:
    hygiene = hygiene or {}
    hubs = hygiene.get("hubs", frozenset())
    flag = hygiene.get("flag", {})
    disp = m["display"].fillna("").drop_duplicates()
    parsed: dict[str, ParsedName | None] = {d: parse_person_name(d) for d in disp}
    # phantom persons: display names with address text glued in ("Oswin Pellqmailcom")
    if hubs:
        for d, p in parsed.items():
            if p is not None and any(glued_name_token(t, hubs) for t in [p.first, *p.middle, *p.last.split()]):
                parsed[d] = None
    glued = sum(1 for d, p in parsed.items() if p is None and any(glued_name_token(t, hubs) for t in d.split())
                and parse_person_name(d, reject_glued=False) is not None)
    m["parsed_ok"] = m["display"].map(lambda d: parsed.get(d) is not None)

    def full_key(d):
        p = parsed.get(d)
        return p.key if p is not None and p.is_full else None

    m["key"] = m["display"].map(full_key)
    # single-token honorific mentions ("Ms. Maxwell") are surname-only; never create persons
    single_hon = (m["source"] == "doc_honorific") & (m["display"].str.count(" ") == 0)
    m.loc[single_hon, "key"] = None

    # --- nickname merge: "Tom Pell" -> "Thomas Pell" when the formal form is attested
    counts = m.dropna(subset=["key"]).groupby("key")["n"].sum()
    firsts = {}
    for d, p in parsed.items():
        if p is not None and p.is_full:
            firsts.setdefault(p.key, (slug(p.first), slug(p.last)))
    nick_map = {}
    for key, (f, l) in firsts.items():
        if f in NICK2FORMAL:
            cands = [(counts.get(f"{formal}-{l}", 0), f"{formal}-{l}") for formal in NICK2FORMAL[f]]
            cands = [c for c in cands if c[0] > 0 and c[1] != key]
            if cands:
                nick_map[key] = max(cands)[1]
    m["nick_of"] = m["key"].map(lambda k: k if k in nick_map else "").fillna("")
    m["key"] = m["key"].map(lambda k: nick_map.get(k, k))

    # --- address -> person (dominant full-name key among displays paired with that address)
    pairs = m[(m["address"] != "") & m["key"].notna()].groupby(["address", "key"])["n"].sum().reset_index()
    addr_key = {}
    for addr, g in pairs.groupby("address"):
        g = g.sort_values("n", ascending=False)
        tot = g["n"].sum()
        if g["n"].iloc[0] / tot >= 0.6:
            addr_key[addr] = g["key"].iloc[0]
    # far-domain garbles of a hub address must not give an unrelated person an address: keep the
    # owner only when it is the hub's owner or the local part carries the owner's name
    suspects = {}
    for addr, (hub, _rule) in flag.items():
        owner = addr_key.get(addr)
        if owner is not None and owner != addr_key.get(hub) and not _local_names_owner(addr, owner):
            del addr_key[addr]
            suspects[addr] = addr_key.get(hub)
    known = set(m["key"].dropna())
    # unpaired addresses: local part first.last / first_last -> known person
    for addr in m.loc[(m["address"] != ""), "address"].drop_duplicates():
        if addr in addr_key or addr in suspects:
            continue
        local = addr.split("@")[0]
        mm = re.fullmatch(r"([a-z]{2,})[._]([a-z]{2,})", local)
        if mm and f"{mm.group(1)}-{mm.group(2)}" in known:
            addr_key[addr] = f"{mm.group(1)}-{mm.group(2)}"
    via_addr = m["key"].isna() & (m["address"] != "")
    m.loc[via_addr, "key"] = m.loc[via_addr, "address"].map(addr_key)
    m["via_address"] = via_addr & m["key"].notna()

    # --- initial forms ("J. Epstein", "Jeffrey E.") -> unique (or dominant) person
    counts = m.dropna(subset=["key"]).groupby("key")["n"].sum()
    by_last_init = defaultdict(list)   # (last_slug, first_initial) -> keys
    by_first_init = defaultdict(list)  # (first_slug, last_initial) -> keys
    for key in counts.index:
        f, _, l = key.partition("-")
        p = firsts.get(key)
        if p:
            f, l = p
        if f and l:
            by_last_init[(l, f[0])].append(key)
            by_first_init[(f, l[0])].append(key)

    def dominant(keys):
        if not keys:
            return None
        c = sorted(((counts.get(k, 0), k) for k in keys), reverse=True)
        tot = sum(x[0] for x in c)
        return c[0][1] if tot and c[0][0] / tot >= 0.8 else None

    init_map = {}
    for d, p in parsed.items():
        if p is None or p.is_full:
            continue
        if p.first_is_initial:
            init_map[d] = dominant(by_last_init.get((slug(p.last), p.first[0].lower()), []))
        else:
            init_map[d] = dominant(by_first_init.get((slug(p.first), p.last[0].lower()), []))
    need = m["key"].isna() & m["display"].isin(init_map.keys())
    m.loc[need, "key"] = m.loc[need, "display"].map(init_map)
    m["via_initial"] = need & m["key"].notna()
    return m, {"parsed": parsed, "addr_key": addr_key, "nick_map": nick_map, "suspects": suspects,
               "stats": {"phantom_displays_rejected": glued, "far_domain_owner_suppressed": len(suspects)}}


# ---------------------------------------------------------------------------
# 3. variant kinds for attested surfaces
# ---------------------------------------------------------------------------

def surface_kind(row, parsed) -> tuple[str, str] | None:
    """(variant text, kind) for an attributed mention."""
    d = row.display
    p = parsed.get(d)
    if row.via_address and (p is None or not p.is_full):
        if d and re.search(r"[A-Za-z]{2}", d) and not re.search(r"[\u2588\[\]]|redact", d, re.I):
            return d.strip(), "display_alias"
        return None
    if p is None:
        return None
    if row.nick_of:
        return f"{p.first} {p.last}", "nickname_full"
    if p.form == "initial_last":
        return f"{p.first} {p.last}", "initial_last"
    if p.form == "first_initial":
        return f"{p.first} {p.last}", "first_initial"
    if p.form == "last_first":
        mid = f" {p.middle[0]}" if p.middle else ""
        return f"{p.last}, {p.first}{mid}", "last_first"
    if p.form == "upper":
        return " ".join([p.first, *p.middle, p.last]).upper(), "upper_full"
    if p.middle:
        return " ".join([p.first, *p.middle, p.last]), "full_middle"
    return f"{p.first} {p.last}", "full"


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------

def build(include_docs: bool = True, processes: int = 8, out: Path = OUT, min_tail: int = 1) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    _log("collecting mentions")
    m = extract.all_mentions(include_docs=include_docs)
    cand = extract.candidates_csv_entries()
    m = pd.concat([m, cand], ignore_index=True)
    _log(f"exploding participants ({len(m):,} rows)")
    m = explode_participants(m)
    _log("address hygiene")
    m, hyg = clean_addresses(m)
    _log(json.dumps(hyg["stats"], default=int))
    _log(f"resolving {m['display'].nunique():,} distinct display strings")
    m, info = resolve(m, hyg)
    hyg_stats = {**hyg["stats"], **info["stats"]}
    parsed = info["parsed"]
    attributed = m.dropna(subset=["key"]).copy()
    attributed = attributed[attributed["key"].str.len() > 3]
    _log(f"attributed mentions: {len(attributed):,} rows / {attributed['n'].sum():,} occurrences, "
         f"{attributed['key'].nunique():,} person keys")

    # --- surfaces
    kinds = {}
    for row in attributed[["display", "via_address", "nick_of"]].drop_duplicates().itertuples(index=False):
        kinds[(row.display, row.via_address, row.nick_of)] = surface_kind(row, parsed)
    attributed["sk"] = [kinds[(d, a, n)] for d, a, n in
                        zip(attributed["display"], attributed["via_address"], attributed["nick_of"])]
    attributed["variant"] = attributed["sk"].map(lambda x: x[0] if x else None)
    attributed["kind"] = attributed["sk"].map(lambda x: x[1] if x else None)
    attributed["variant_key"] = attributed["variant"].map(lambda v: variant_key(v) if isinstance(v, str) and v else None)

    # --- persons: canonical first/last/middle from full surfaces
    full_rows = attributed[attributed["kind"].isin(["full", "full_middle", "last_first", "upper_full"])]
    canon = {}
    mixed_case: set[str] = set()   # persons attested in mixed case ("Oswin Pell", not "OSWIN PELL")
    for key, g in full_rows.groupby("key"):
        best = Counter()
        mids = Counter()
        for d, n in zip(g["display"], g["n"]):
            p = parsed.get(d)
            if p is None:
                continue
            # prefer mixed-case original spellings
            weight = n * (2 if not (d.isupper() or d.islower()) else 1)
            best[(p.first, p.last)] += weight
            if p.middle:
                mids[" ".join(p.middle)] += n
            if not (d.isupper() or d.islower()):
                mixed_case.add(key)
        if best:
            (f, l), _ = best.most_common(1)[0]
            canon[key] = (f, l, mids.most_common(1)[0][0].split() if mids else [])
    # keys only reached via nickname/address/initials but with no full surface are dropped
    attributed = attributed[attributed["key"].isin(canon)]

    # --- variants table skeleton: generated + attested
    vrows = {}  # (key, variant_key) -> dict

    def add(key, text, kind, attested_src=None, generated=False):
        vk = variant_key(text)
        if len(vk) < 2:
            return
        r = vrows.get((key, vk))
        if r is None:
            r = vrows[(key, vk)] = {"person_key": key, "variant": text, "variant_key": vk, "kind": kind,
                                    "generated": False, "attested_in": set()}
        if generated:
            r["generated"] = True
        if attested_src:
            r["attested_in"].add(attested_src)

    for key, (f, l, mid) in canon.items():
        for text, kind in generate_variants(f, l, mid):
            add(key, text, kind, generated=True)
        for text, kind in nickname_variants(f, l):
            add(key, text, kind, generated=True)  # kept only if attested (text or merged nickname)
        for lp in email_local_parts(f, l):
            add(key, lp, "email_local_generated", generated=True)

    att = attributed.dropna(subset=["variant_key"])
    agg = att.groupby(["key", "variant_key", "variant", "kind", "source"], dropna=False)["n"].sum().reset_index()
    for r in agg.itertuples(index=False):
        add(r.key, r.variant, r.kind, attested_src=r.source)
    # surname-only honorific mentions attest "Last" and "Title Last" for persons sharing the surname
    hon = m[(m["source"] == "doc_honorific") & (m["display"].str.count(" ") == 0)]
    hon_counts = hon.groupby(["display", "role"])["n"].sum()
    last_index = defaultdict(list)
    for key, (f, l, _) in canon.items():
        last_index[variant_key(l)].append(key)
    person_tot = attributed.groupby("key")["n"].sum()
    hon_rows = []
    for (d, role), n in hon_counts.items():
        for key in last_index.get(variant_key(d), []):
            if person_tot.get(key, 0) >= 3:
                add(key, canon[key][1], "last", attested_src="doc_honorific")
                t = f"{role}. {canon[key][1]}" if role in {"Mr", "Mrs", "Ms", "Dr", "Prof", "Sen", "Rep", "Gov", "Det",
                                                           "Sgt", "Lt", "Capt", "Hon", "Rev"} else f"{role} {canon[key][1]}"
                add(key, t, "title_last", attested_src="doc_honorific")
                hon_rows.append((key, variant_key(t), t, int(n)))
    # emails: addresses resolved to persons
    for addr, key in info["addr_key"].items():
        if key in canon:
            add(key, addr, "email", attested_src="email_header")
            add(key, addr.split("@")[0], "email_local", attested_src="email_header")
    # far-domain OCR garbles of a hub address: kept as a weak hint on the hub's owner only
    for addr, key in info["suspects"].items():
        if key in canon:
            add(key, addr, "email_ocr_suspect", attested_src="email_header")

    variants = pd.DataFrame(vrows.values())
    variants["attested_in"] = variants["attested_in"].map(lambda s: ",".join(sorted(s)))
    _log(f"variants before text scan: {len(variants):,}")

    # --- attributed statistics per (person, variant)
    att_stats = att.groupby(["key", "variant_key"]).agg(
        n_attributed=("n", "sum"), n_threads=("thread_id", "nunique"),
        first_seen=("date", "min"), last_seen=("date", "max")).reset_index()
    batch_att = att.groupby(["key", "variant_key", "batch"])["n"].sum()
    batches_att = defaultdict(Counter)
    for (k, vk, b), n in batch_att.items():
        batches_att[(k, vk)][str(b)] += int(n)
    for k, vk, t, n in hon_rows:
        batches_att[(k, vk)]["doc_honorific"] += 0  # presence marker only
    hon_n = Counter()
    for k, vk, t, n in hon_rows:
        hon_n[(k, vk)] += n

    # --- text count pass
    stats = None
    if include_docs:
        keys = {vk: i for i, vk in enumerate(variants["variant_key"].drop_duplicates())}
        vk_kinds = variants.groupby("variant_key")["kind"].agg(set)
        multi = {keys[vk] for vk, ks in vk_kinds.items() if (" " in vk or "@" in vk) and (ks & SPECIFIC_KINDS or "title_last" in ks)}
        _log(f"text scan over documents-full: {len(keys):,} keys ({len(multi):,} multi-token)")
        from .textscan import count_variants
        stats = count_variants(keys, multi, extract.doc_shards(), processes=processes)
        inv = {i: vk for vk, i in keys.items()}
        n_text, n_docs, n_upper, vnear, vdocs = Counter(), Counter(), Counter(), Counter(), Counter()
        batches_txt = defaultdict(Counter)
        for (vid, b), n in stats["occ"].items():
            n_text[inv[vid]] += n
            batches_txt[inv[vid]][b] += n
        for (vid, b), n in stats["docs"].items():
            n_docs[inv[vid]] += n
        for vid, n in stats["upper"].items():
            n_upper[inv[vid]] += n
        for vid, n in stats["victim_near"].items():
            vnear[inv[vid]] += n
        for vid, n in stats["victim_docs"].items():
            vdocs[inv[vid]] += n
        variants["n_text"] = variants["variant_key"].map(n_text).fillna(0).astype("int64")
        variants["n_text_docs"] = variants["variant_key"].map(n_docs).fillna(0).astype("int64")
        variants["n_text_upper"] = variants["variant_key"].map(n_upper).fillna(0).astype("int64")
        variants["victim_near"] = variants["variant_key"].map(vnear).fillna(0).astype("int64")
        variants["victim_docs"] = variants["variant_key"].map(vdocs).fillna(0).astype("int64")
        txt_att = variants["n_text"] > 0
        variants.loc[txt_att, "attested_in"] = variants.loc[txt_att, "attested_in"].map(
            lambda s: ",".join(sorted(set(filter(None, s.split(","))) | {"doc_text"})))
    else:
        batches_txt = {}
        for c in ["n_text", "n_text_docs", "n_text_upper", "victim_near", "victim_docs"]:
            variants[c] = 0

    variants = variants.merge(att_stats, how="left", left_on=["person_key", "variant_key"],
                              right_on=["key", "variant_key"]).drop(columns=["key"])
    variants["n_attributed"] = variants["n_attributed"].fillna(0).astype("int64") + [
        hon_n.get((k, vk), 0) for k, vk in zip(variants["person_key"], variants["variant_key"])]
    variants["n_threads"] = variants["n_threads"].fillna(0).astype("int64")
    variants["batches"] = [json.dumps(dict((batches_att.get((k, vk), Counter()) + Counter(batches_txt.get(vk, {})))
                                           .most_common()))
                           for k, vk in zip(variants["person_key"], variants["variant_key"])]
    variants["attested"] = variants["attested_in"] != ""
    variants = prune_nicknames(variants)
    variants["n_total"] = variants["n_attributed"] + variants["n_text"]
    variants["n_persons_sharing"] = variants.groupby("variant_key")["person_key"].transform("nunique")

    # --- persons
    pt = attributed.groupby("key")
    persons = pd.DataFrame({
        "person_key": list(canon.keys()),
        "first": [c[0] for c in canon.values()],
        "last": [c[1] for c in canon.values()],
        "middle": [" ".join(c[2]) for c in canon.values()],
    })
    persons["display_name"] = persons["first"] + " " + persons["last"]
    src = attributed.groupby(["key", "source"])["n"].sum().unstack(fill_value=0)
    for s in ["people", "imessage", "email_header", "doc_header", "doc_honorific", "candidates_csv"]:
        persons[f"n_{s}"] = persons["person_key"].map(src[s] if s in src else {}).fillna(0).astype("int64")
    persons["sources"] = persons["person_key"].map(
        attributed.groupby("key")["source"].agg(lambda s: ",".join(sorted(set(s))))).fillna("")
    persons["n_sources"] = persons["sources"].str.count(",") + 1
    persons["n_threads"] = persons["person_key"].map(pt["thread_id"].nunique()).fillna(0).astype("int64")
    persons["first_seen"] = persons["person_key"].map(pt["date"].min())
    persons["last_seen"] = persons["person_key"].map(pt["date"].max())
    persons["emails"] = persons["person_key"].map(
        variants[variants["kind"] == "email"].groupby("person_key")["variant"].agg(lambda s: ",".join(sorted(s)))
    ).fillna("")
    vfull = variants[variants["kind"].isin(["full", "full_middle", "last_first", "upper_full"])]
    persons["n_text_full"] = persons["person_key"].map(vfull.groupby("person_key")["n_text"].sum()).fillna(0).astype("int64")
    persons["n_mentions"] = persons[[c for c in persons.columns if c.startswith("n_") and c not in
                                     ("n_sources", "n_threads")]].sum(axis=1)
    # OCR-suspect: edit distance 1 (in first or last slug) from a person with >= 10x the mentions
    persons["ocr_suspect_of"] = _ocr_suspects(persons, mixed_case)
    # victim context (person-specific variants only)
    vs = variants[variants["kind"].isin(SPECIFIC_KINDS | {"title_last"}) & (variants["n_persons_sharing"] == 1)]
    persons["victim_near"] = persons["person_key"].map(vs.groupby("person_key")["victim_near"].sum()).fillna(0).astype("int64")
    persons["victim_docs"] = persons["person_key"].map(vs.groupby("person_key")["victim_docs"].sum()).fillna(0).astype("int64")
    public = set(extract.connect().sql("SELECT id FROM people WHERE source IN ('rekognition','email_resolution','contact_filter')").df()["id"])
    persons["public_figure"] = persons["person_key"].isin(public)
    vs_multi = vs[vs["variant_key"].str.contains(" ")]
    persons["n_text_specific"] = persons["person_key"].map(vs_multi.groupby("person_key")["n_text"].sum()).fillna(0).astype("int64")
    persons["n_docs_specific"] = persons["person_key"].map(vs_multi.groupby("person_key")["n_text_docs"].sum()).fillna(0).astype("int64")
    persons["victim_near_share"] = persons["victim_near"] / persons["n_text_specific"].clip(lower=1)
    persons["victim_doc_share"] = persons["victim_docs"] / persons["n_docs_specific"].clip(lower=1)
    persons["victim_context"] = victim_rule(persons)
    persons["tier"] = 3
    persons.loc[persons["n_mentions"] >= 10, "tier"] = 2
    persons.loc[(persons["n_mentions"] >= 100) | persons["public_figure"] | (persons["n_candidates_csv"] > 0), "tier"] = 1
    persons["confidence"] = "low"
    persons.loc[(persons["n_sources"] >= 2) | (persons["n_mentions"] >= 5), "confidence"] = "medium"
    persons.loc[((persons["n_sources"] >= 2) & (persons["n_mentions"] >= 10)) | persons["public_figure"], "confidence"] = "high"
    persons.loc[persons["ocr_suspect_of"].notna(), "confidence"] = "low"

    # --- exclusion (no name strings leave this function for excluded persons)
    excl_keys = set(persons.loc[persons["victim_context"], "person_key"])
    excluded = persons[persons["victim_context"]][["person_key", "n_mentions", "n_sources", "n_threads",
                                                   "n_text_specific", "n_docs_specific", "victim_near",
                                                   "victim_docs", "victim_near_share", "victim_doc_share"]].copy()
    excluded.insert(0, "person_hash", excluded["person_key"].map(person_hash))
    excluded = excluded.drop(columns=["person_key"])
    excluded.to_parquet(out / "excluded_persons.parquet", index=False)

    persons = persons[~persons["person_key"].isin(excl_keys)].sort_values("n_mentions", ascending=False)
    variants = variants[~variants["person_key"].isin(excl_keys)]
    # a variant string shared with an excluded person must not be exported either
    excl_vk = set(pd.DataFrame(vrows.values()).query("person_key in @excl_keys")["variant_key"]) if excl_keys else set()
    shared_with_excluded = variants["variant_key"].isin(excl_vk) & variants["kind"].isin(SPECIFIC_KINDS)
    variants = variants[~shared_with_excluded]
    variants = variants.sort_values(["person_key", "n_total"], ascending=[True, False])
    cols = ["person_key", "variant", "variant_key", "kind", "attested", "generated", "attested_in", "n_total",
            "n_attributed", "n_text", "n_text_docs", "n_text_upper", "n_threads", "batches", "first_seen",
            "last_seen", "n_persons_sharing", "victim_near", "victim_docs"]
    variants[cols].to_parquet(out / "variants.parquet", index=False)
    persons.to_parquet(out / "persons.parquet", index=False)

    ment = att[~att["key"].isin(excl_keys)][["key", "variant_key", "source", "role", "thread_id", "batch", "date", "n"]]
    ment = ment.rename(columns={"key": "person_key"})
    ment["batch"] = ment["batch"].astype(str)
    ment["thread_id"] = ment["thread_id"].astype(str)
    ment.to_parquet(out / "mentions.parquet", index=False)
    if stats is not None:
        inv = {i: vk for vk, i in keys.items()}
        allowed = set(variants["variant_key"])
        to = pd.DataFrame([(inv[v], d, b, n) for v, d, b, n in stats["doc_occ"] if inv[v] in allowed],
                          columns=["variant_key", "doc_id", "batch", "n"])
        to.to_parquet(out / "text_occurrences.parquet", index=False)

    summary = postprocess(out)
    summary.update({
        "address_hygiene": hyg_stats,
        "excluded_victim_context": int(len(excl_keys)),
        "text_scan_docs": stats["n_docs_total"] if stats else 0,
        "text_scan_victim_context_docs": stats["n_victim_docs_total"] if stats else 0,
    })
    (out / "build_stats.json").write_text(json.dumps(summary, indent=2, default=int))
    _log(json.dumps(summary, indent=2, default=int))
    return summary


# Victim-context rule. A person is excluded when their name is concentrated in victim-protective
# material: >= VICTIM_DOC_SHARE of the documents naming them are victim-context documents, or
# >= VICTIM_NEAR_SHARE of their text occurrences have a victim term within 150 chars, or they have
# a victim hit but fewer than VICTIM_MIN_DOCS documents in total (too little evidence to clear them).
# Persons in jmail people.parquet (public figures) are exempt.
VICTIM_DOC_SHARE = 0.10
VICTIM_NEAR_SHARE = 0.10
VICTIM_MIN_DOCS = 20


def victim_rule(p: pd.DataFrame) -> pd.Series:
    any_hit = (p["victim_near"] > 0) | (p["victim_docs"] > 0)
    concentrated = (p["victim_doc_share"] >= VICTIM_DOC_SHARE) | (p["victim_near_share"] >= VICTIM_NEAR_SHARE)
    thin = p["n_docs_specific"] < VICTIM_MIN_DOCS
    return any_hit & (concentrated | thin) & ~p["public_figure"]


DATE_MIN, DATE_MAX = pd.Timestamp("1980-01-01"), pd.Timestamp("2026-12-31")


def _alias_ok(text: str, first: str, last: str, locals_: set[str]) -> bool:
    """A display alias must share a name token with the person (prefix either way, >= 3 chars)
    or equal one of the person's email local parts."""
    f, l = slug(first).replace("-", ""), slug(last).replace("-", "")
    for t in re.split(r"[^a-z]+", variant_key(text)):
        if len(t) < 2:
            continue
        if t in locals_:
            return True
        if len(t) >= 3 and any(n and (n.startswith(t) or t.startswith(n)) for n in (f, l)):
            return True
    return False


def postprocess(out: Path = OUT) -> dict:
    """Clean-ups that do not need the text scan; rewrites variants/persons/person_db in place.

    * nickname pruning (prune_nicknames)
    * display_alias must look like the person (_alias_ok); email_local must be >= 4 chars and not a stop word
    * variant text whitespace normalized
    * first_seen/last_seen recomputed from mentions.parquet with dates clipped to 1980..2026
    """
    from .names import NON_NAME_WORDS
    v = pd.read_parquet(out / "variants.parquet")
    p = pd.read_parquet(out / "persons.parquet")
    v = prune_nicknames(v)
    v["variant"] = v["variant"].str.replace(r"\s+", " ", regex=True).str.strip()
    fl = dict(zip(p["person_key"], zip(p["first"], p["last"])))
    locals_ = defaultdict(set)
    for pk, t in zip(v.loc[v["kind"] == "email", "person_key"], v.loc[v["kind"] == "email", "variant_key"]):
        locals_[pk].add(re.sub(r"[^a-z]", "", t.split("@")[0]))
    keep = []
    for pk, kind, text, vk in zip(v["person_key"], v["kind"], v["variant"], v["variant_key"]):
        if kind == "display_alias":
            keep.append(_alias_ok(text, *fl[pk], locals_[pk]))
        elif kind == "email_local":
            keep.append(len(vk) >= 4 and vk not in NON_NAME_WORDS)
        else:
            keep.append(True)
    v = v[keep]
    m = pd.read_parquet(out / "mentions.parquet", columns=["person_key", "variant_key", "date"])
    m = m[(m["date"] >= DATE_MIN) & (m["date"] <= DATE_MAX)]
    d = m.groupby(["person_key", "variant_key"])["date"].agg(["min", "max"])
    idx = pd.MultiIndex.from_arrays([v["person_key"], v["variant_key"]])
    v["first_seen"] = d["min"].reindex(idx).values
    v["last_seen"] = d["max"].reindex(idx).values
    dp = m.groupby("person_key")["date"].agg(["min", "max"])
    p["first_seen"] = p["person_key"].map(dp["min"])
    p["last_seen"] = p["person_key"].map(dp["max"])
    v["n_persons_sharing"] = v.groupby("variant_key")["person_key"].transform("nunique")
    v.to_parquet(out / "variants.parquet", index=False)
    p.to_parquet(out / "persons.parquet", index=False)
    write_person_db(p, v, out / "person_db.json")
    return {
        "persons": int(len(p)),
        "persons_by_confidence": p["confidence"].value_counts().to_dict(),
        "persons_by_tier": {int(k): int(n) for k, n in p["tier"].value_counts().items()},
        "persons_ocr_suspect": int(p["ocr_suspect_of"].notna().sum()),
        "persons_by_source": {s: int((p[f"n_{s}"] > 0).sum()) for s in
                              ["people", "imessage", "email_header", "doc_header", "doc_honorific", "candidates_csv"]},
        "variants": int(len(v)),
        "variants_by_kind": v["kind"].value_counts().to_dict(),
        "variants_attested": int(v["attested"].sum()),
        "variants_generated_only": int((~v["attested"]).sum()),
        "variants_by_attestation_source": dict(Counter(s for a in v["attested_in"] for s in a.split(",") if s)),
    }


def prune_nicknames(variants: pd.DataFrame) -> pd.DataFrame:
    """Generated nicknames survive only when attested. A bare nickname ("Bill") found in document
    text says nothing about the person, so it is kept only if the person's nickname_full form
    ("Bill Smith") is attested."""
    drop = variants["kind"].isin(["nickname", "nickname_full"]) & ~variants["attested"]
    v = variants[~drop]
    nf = v[v["kind"] == "nickname_full"]
    ok = set(zip(nf["person_key"], nf["variant_key"].str.split(" ").str[0]))
    keep = [k != "nickname" or (pk, vk) in ok for k, pk, vk in zip(v["kind"], v["person_key"], v["variant_key"])]
    return v[keep]


def _lev(a: str, b: str, cap: int = 2) -> int:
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
    return prev[-1]


def _ocr_similar(a: str, b: str) -> bool:
    """Likely OCR corruption/truncation of each other: edit distance 1 (2 for >= 6 chars) or prefix."""
    if a == b:
        return False
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 4 and long_.startswith(short) and len(long_) - len(short) <= 6:
        return True
    return _lev(a, b) <= (2 if min(len(a), len(b)) >= 6 else 1)


_GARBLE_MARKS = re.compile(r"^l[^aeiouyl]|[0-9]|vv|ii|[^aeiou]{5}")


def _garble_score(key: str) -> int:
    """Rough count of OCR-looking features in a person key ('lttihadieh' scores, 'oswin-pell' not)."""
    return sum(len(_GARBLE_MARKS.findall(part)) for part in key.split("-"))


def _ocr_suspects(persons: pd.DataFrame, mixed_case: set[str] | None = None) -> list:
    """For each person, the key of a >= 10x more frequent person it is an OCR misreading of; None
    otherwise. Two rules:
      * first (or last) name equal and the other part OCR-similar (_ocr_similar);
      * confusion-skeleton twins (hygiene.skeleton of first and last both equal).
    Both only when the frequent form looks at least as clean as the rare one: attested in mixed
    case if the rare one is, and no more OCR-looking features (_garble_score). A frequent garble
    does not swallow the correct spelling."""
    tot = dict(zip(persons["person_key"], persons["n_mentions"]))
    fl = {k: (slug(f), slug(l)) for k, f, l in zip(persons["person_key"], persons["first"], persons["last"])}
    mixed = mixed_case if mixed_case is not None else set(tot)

    def cleaner(o: str, k: str) -> bool:  # o may be the canonical form of k
        return not (k in mixed and o not in mixed) and _garble_score(o) <= _garble_score(k)

    res = {}
    for pos in (0, 1):
        groups = defaultdict(list)
        for k, parts in fl.items():
            groups[parts[1 - pos]].append(k)
        for fixed, keys in groups.items():
            big = [k for k in keys if tot[k] >= 20]
            if not big:
                continue
            for k in keys:
                for o in big:
                    if o != k and tot[o] >= 10 * max(tot[k], 1) and _ocr_similar(fl[k][pos], fl[o][pos]) \
                            and cleaner(o, k):
                        if k not in res or tot[o] > tot[res[k]]:
                            res[k] = o
    twins = defaultdict(list)
    for k, (f, l) in fl.items():
        twins[(skeleton(f), skeleton(l))].append(k)
    for keys in twins.values():
        if len(keys) < 2:
            continue
        keys = sorted(keys, key=lambda k: -tot[k])
        for o in keys:
            if tot[o] < 20:
                break
            for k in keys:
                if k == o or k in res or tot[o] < 10 * max(tot[k], 1):
                    continue
                if cleaner(o, k):
                    res[k] = o
    # follow chains (a -> b -> c) to the most frequent root
    for k in list(res):
        seen = {k}
        while res[k] in res and res[k] not in seen:
            seen.add(res[k])
            res[k] = res[res[k]]
    return [res.get(k) for k in persons["person_key"]]


def write_person_db(persons: pd.DataFrame, variants: pd.DataFrame, path: Path) -> None:
    """Export in reference/unredact person-database schema (names + persons)."""
    keep = persons[persons["ocr_suspect_of"].isna()]
    tiers = dict(zip(keep["person_key"], keep["tier"]))
    mt = {"full": "full", "full_middle": "full", "upper_full": "full", "last_first": "full",
          "first": "first", "last": "last", "nickname": "nickname", "nickname_full": "nickname_full",
          "initial_last": "initial_last", "title_last": "last", "first_initial": "full",
          "display_alias": "nickname"}
    names: dict[str, list] = {}
    v = variants[variants["person_key"].isin(tiers) & variants["kind"].isin(mt)]
    for key, vk, kind in zip(v["person_key"], v["variant_key"], v["kind"]):
        lst = names.setdefault(vk, [])
        m = mt[kind]
        if not any(e["person_id"] == key and e["match_type"] == m for e in lst):
            lst.append({"person_id": key, "match_type": m, "tier": int(tiers[key])})
    persons_out = {k: {"name": n, "category": c, "tier": int(t)} for k, n, c, t in
                   zip(keep["person_key"], keep["display_name"],
                       keep["sources"].str.split(",").str[0].fillna("corpus"), keep["tier"])}
    path.write_text(json.dumps({"names": names, "persons": persons_out}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-docs", action="store_true", help="skip documents-full (headers, honorifics, text scan)")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    build(include_docs=not a.no_docs, processes=a.processes, out=a.out)


if __name__ == "__main__":
    main()
