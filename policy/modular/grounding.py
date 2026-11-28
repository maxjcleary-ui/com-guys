"""Ground tray requests and reject ambiguous alternatives."""

import re

PART = re.compile(
    r"\b(?:(m\d+)(?:\s*[x×]\s*\d+(?:\.\d+)?)?\s+)?"
    r"(bolts?|screws?|nuts?|washers?|rings?)\b"
)
TRAY = re.compile(r"\b(?:tray|bin|catch basin|collection recess|container)\b")
SEAT = re.compile(r"\b(?:bore|socket|hole|pocket|peg|stud|onto|around)\b")
CLAUSE = re.compile(r"[.;,]|\b(?:then|and\s+(?=(?:put|set|place|drop|move|transfer|slide|insert|seat|lay|deposit|collect)\b))")
LOCATION = re.compile(r"\b(?:in|inside|into|within|to|on|onto)\s+(?:the\s+|a\s+)?$")
LEAVE = re.compile(r"\b(?:leave|ignore|do not|don't|without moving|keep)\b")
POSITION = re.compile(r"\b(?:leftmost|rightmost|nearer the tray|closest to the tray|farthest from the tray)\b")
REFERENCE = re.compile(r"\b(?:closest|nearest|farthest)\s+(?:to|from)\s+(?:the\s+)?$")
ALIASES = {"screw": "bolt", "ring": "washer"}


def named_parts(text):
    parts = {}
    for metric, noun in PART.findall(text):
        noun = noun.removesuffix("s")
        parts[(ALIASES.get(noun, noun), int(metric[1:]) if metric else None)] = True
    return parts


def tray_requests(instruction):
    requests = []
    prior_parts = {}
    for clause in CLAUSE.split(instruction):
        if LEAVE.search(clause):
            prior_parts = {}
            continue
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
