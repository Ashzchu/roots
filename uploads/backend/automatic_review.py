"""Deterministic publication checks. These do not verify historical claims."""
import re


def review_reason(contribution, corpus, basis):
    c = contribution
    if c.sensitive or c.visibility != "public" or not c.consent:
        return "This account needs public sharing consent and must exclude sensitive material."
    if not c.author_id:
        return "Submit this account from a signed-in contributor profile."
    text = f"{c.title} {c.text}"
    if re.search(r"\b(?:kill all|rape threat|publish their address|child pornography)\b", text, re.I):
        return "Remove threats, requests to expose private details, or exploitative material."
    return None
