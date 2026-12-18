"""Hand-verified transcriptions of visible text runs (no redacted content).

Each segment is a run of visible text between redaction bars / line ends.
`x` and `y0` are rough positions (page-image pixels) from the OCR layer; the
fitter searches around them. `alts` are alternative readings where the OCR
layer or the eye is unsure (e.g. straight vs curly apostrophe); the fitter
keeps the reading that renders best. `style` selects the font face.
"""

SEGMENTS: dict[tuple[str, int], list[dict]] = {
    ("EFTA00037366", 0): [
        {"id": "subject", "text": "Co-conspirators", "x": 147, "y0": 95},
        {"id": "date", "text": "Sun, 07 Jul 2019 17:32:11 +0000", "x": 148, "y0": 117},
        {"id": "importance", "text": "Normal", "x": 147, "y0": 139},
        {"id": "l1a", "text": "does not need to head out. We made contact with", "x": 108, "y0": 202},
        {"id": "l1b", "text": "last night in NY.", "x": 472, "y0": 202},
        {"id": "l2a", "text": "Contact was made with", "x": 45, "y0": 238},
        {"id": "l3a", "text": "Attempts were made to", "x": 45, "y0": 274},
        {"id": "l3b", "text": "and Brunel.", "x": 279, "y0": 274},
        {"id": "l3c", "text": "is confirmed to live in NY but was away for the", "x": 439, "y0": 274},
        {"id": "l4", "text": "holiday weekend.", "x": 45, "y0": 292},
        {"id": "l5a", "text": "We did not have a good address for", "x": 45, "y0": 328},
        {"id": "l5b", "text": ", but attempt was made at a residence in NY.", "x": 312, "y0": 328},
        {"id": "l6", "text": "Attempts to Maxwell are being made in Boston today.", "x": 45, "y0": 364},
        {"id": "l7a", "text": "will be approached in FL and", "x": 98, "y0": 400},
        {"id": "l7b", "text": "in NY but haven't as of yet.", "x": 342, "y0": 400,
         "alts": ["in NY but haven\u2019t as of yet."]},
        {"id": "l8", "text": "I do not know about Ohio contacting Wexner.", "x": 45, "y0": 436},
        {"id": "l9a", "text": "On Jul 7, 2019 12:24 PM, \"", "x": 44, "y0": 490,
         "alts": ["On Jul 7, 2019 12:24 PM, \u201c"]},
        {"id": "l9b", "text": "> wrote:", "x": 541, "y0": 490},
        {"id": "l10", "text": "When you get a chance can you give me an update on the status of the 10 CO "
                              "conspirators? Do we need", "x": 58, "y0": 508},
        {"id": "l11a", "text": "to head out on", "x": 122, "y0": 526},
        {"id": "l12", "text": "FBI New York", "x": 59, "y0": 580},
        # bold header labels (Times New Roman Bold is not available; Liberation Serif Bold is metric-compatible)
        {"id": "h_subject", "text": "Subject:", "x": 87, "y0": 96, "style": "bold"},
        {"id": "h_date", "text": "Date:", "x": 107, "y0": 117, "style": "bold"},
        {"id": "h_importance", "text": "Importance:", "x": 61, "y0": 139, "style": "bold"},
    ],
    ("EFTA00513855", 1): [
        {"id": "dev1", "text": "NYC024329.aff4/Macintosh HD", "x": 139, "y0": 46,
         "alts": ["NYCO24329.aff4/Macintosh HD"]},
        {"id": "path1a", "text": "/Users/karyna/Library/Mail/V6/1B90A3EB-C561-4DB6-A847-27A656F13C1A/INBOX.mbox/4",
         "x": 139, "y0": 77},
        {"id": "path1b", "text": "23B1948-4823-4372-8F13-F70BCF7860AF/Data/0/0/1/Messages/100588.emlx",
         "x": 139, "y0": 95},
        {"id": "srctype1", "text": "Mac Mail", "x": 140, "y0": 117},
        {"id": "id1", "text": "1334486", "x": 140, "y0": 201},
        {"id": "contact1", "text": "Contact", "x": 382, "y0": 240},
        {"id": "dev2", "text": "NYC024329.aff4/Macintosh HD", "x": 181, "y0": 261,
         "alts": ["NYCO24329.aff4/Macintosh HD"]},
        {"id": "created2", "text": "2016-03-24 16:28:45 (UTC)", "x": 181, "y0": 451},
        {"id": "h_srctype1", "text": "SourceType", "x": 51, "y0": 117, "style": "bold"},
    ],
}

FONT_FILES = {
    "regular": ["fonts/fonts/times.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"],
    "bold": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
}
