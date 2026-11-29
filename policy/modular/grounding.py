"""Ground tray requests and reject ambiguous alternatives."""

import re

PART = re.compile(
    r"\b(?:(m\d+)(?:\s*[x×]\s*\d+(?:\.\d+)?)?\s+)?"
    r"(bolts?|screws?|nuts?|washers?|rings?)\b"
)
TRAY = re.compile(r"\b(?:tray|bin|catch basin|collection recess|container)\b")
SEAT = re.compile(r"\b(?:bore|socket|hole|pocket|peg|stud|onto|around)\b")
CLAUSE = re.compile(
    r"[.;,]|\b(?:then|(?:and|but)\s+(?=(?:put|set|place|drop|move|transfer|slide|insert|seat|lay|deposit|collect"
    r"|leave|ignore|keep|do not|don't|dont|avoid)\b))"
)
LOCATION = re.compile(r"\b(?:in|inside|into|within|to|on|onto)\s+(?:the\s+|a\s+)?$")
LEAVE = re.compile(r"\b(?:leave|ignore|do not|don't|without moving|keep)\b")
POSITION = re.compile(r"\b(?:leftmost|rightmost|nearer the tray|closest to the tray|farthest from the tray"
                      r"|larger|largest|bigger|biggest|longer|longest|smaller|smallest|shorter|shortest|little)\b")
LARGEST = {"larger", "largest", "bigger", "biggest", "longer", "longest"}
SMALLEST = {"smaller", "smallest", "shorter", "shortest", "little"}
REFERENCE = re.compile(r"\b(?:closest|nearest|farthest)\s+(?:to|from)\s+(?:the\s+)?$")
ALIASES = {"screw": "bolt", "ring": "washer"}


def named_parts(text):
    parts = {}
    for metric, noun in PART.findall(text):
        noun = noun.removesuffix("s")
        parts[(ALIASES.get(noun, noun), int(metric[1:]) if metric else None)] = True
    return parts


def size_relation(position):
    """'largest' / 'smallest' for a relative-size word, else None (a spatial relation or nothing)."""
    if position in LARGEST:
        return "largest"
    if position in SMALLEST:
        return "smallest"
    return None


def excluded_kinds(instruction):
    """Part kinds a leave/ignore/keep clause says must not move."""
    kinds = set()
    for clause in CLAUSE.split(instruction):
        if LEAVE.search(clause) and not TRAY.search(clause[LEAVE.search(clause).end():]):
            kinds |= {kind for kind, _ in named_parts(clause) if kind}
    return kinds


# A part stacked on another part (a washer over a standing bolt's shank): no skill for it yet.
STACK = re.compile(r"\b(?:onto|over|on|around)\s+(?:the\s+|its\s+|a\s+)?(?:\w+\s+){0,2}(?:bolt|screw|shank|stud)s?\b")
DESTINATION_VERB = re.compile(r"\b(?:put|set|place|drop|move|transfer|slide|insert|seat|lay|deposit|collect|carry"
                              r"|pick|stand|align|bring|take|get)\b")


def tray_requests(instruction):
    requests = []
    prior_parts = {}
    last_tray = False
    for clause in CLAUSE.split(instruction):
        if not clause.strip():
            continue
        if LEAVE.search(clause):
            prior_parts = {}
            last_tray = False
            continue
        if (last_tray and not TRAY.search(clause) and not SEAT.search(clause)
                and not DESTINATION_VERB.search(clause) and named_parts(clause)):
            # "move the bolt to the tray, then the nut": an elliptical clause keeps the last destination.
            for kind, size in named_parts(clause):
                if (kind, size, None) not in requests:
                    requests.append((kind, size, None))
            continue
        last_tray = bool(TRAY.search(clause)) and not SEAT.search(clause)
        if not TRAY.search(clause) and not SEAT.search(clause):
            prior_parts = named_parts(clause) or prior_parts
        for destination in TRAY.finditer(clause):
            source = clause[:destination.start()]
            relation = LOCATION.search(source)
            if relation is None or SEAT.search(source) or REFERENCE.search(source):
                continue
            if SEAT.search(clause[destination.end():]):
                continue
            position = POSITION.search(source)
            parts = named_parts(source[:relation.start()])
            if not parts and re.search(r"\b(?:it|them)\b", source):
                parts = prior_parts
            if not parts:
                parts = {(None, None): True}
            for kind, size in parts:
                request = (kind, size, position[0] if position else None)
                if request not in requests:
                    requests.append(request)
            prior_parts = {}
    return requests


# Fixture destinations named by their noun, whatever the verb or preposition ("align the nut with its pocket",
# "put the bolt into the bore that fits it"). Text supplies the part kind and size; the goal views pick the seat.
POCKET = re.compile(r"\b(?:in|into|inside|within|with|to|against|onto)\s+(?:the\s+|its\s+|a\s+)?(?:\w+\s+){0,2}"
                    r"(?:pocket|recess|hex(?:agonal)?\s+socket)s?\b")
BORE = re.compile(r"\b(?:in|into|inside|within|with|to|onto)\s+(?:the\s+|its\s+|a\s+)?(?:\w+\s+){0,2}"
                  r"(?:hole|bore|socket)s?\b")
GENERIC = re.compile(r"\b(?:fasteners?|parts?|pieces?|hardware|items?|objects?|components?)\b")


def fixture_requests(instruction):
    """(pocket_size, bore_request) from destination nouns: None when that destination is not asked for.
    pocket_size: 0 (any, the goal view decides) or a metric size. bore_request: a metric size, 0 for the
    smaller bolt, -2 for the bolt the goal view shows (bolt_skill.bolt_target)."""
    pocket = bore = None
    for clause in CLAUSE.split(instruction):
        if LEAVE.search(clause):
            continue
        parts = named_parts(clause)
        kinds = {kind for kind, _ in parts}
        generic = bool(GENERIC.search(clause))
        if POCKET.search(clause) and ("nut" in kinds or (generic and not kinds)):
            sizes = [size for kind, size in parts if kind == "nut" and size]
            pocket = sizes[0] if sizes else 0
        elif BORE.search(clause) and not POCKET.search(clause) and ("bolt" in kinds or (generic and not kinds)):
            sizes = [size for kind, size in parts if kind == "bolt" and size]
            position = POSITION.search(clause)
            bore = sizes[0] if sizes else 0 if position and size_relation(position[0]) == "smallest" else -2
    return pocket, bore
