"""Lightweight shared text preprocessing for English and Malay reviews."""

import html
import re


# Strip standard HTML elements while preserving text like "<3" and "x < y".
_ELEMENTS = (
    "a abbr address area article aside audio b base bdi bdo big blockquote body br "
    "button canvas caption center cite code col colgroup data datalist dd del details "
    "dfn dialog div dl dt em embed fieldset figcaption figure font footer form "
    "h1 h2 h3 h4 h5 h6 head header hgroup hr html i iframe img input ins kbd "
    "label legend li link main map mark menu meta meter nav noscript object ol "
    "optgroup option output p param picture pre progress q rp rt ruby s samp "
    "script search section select slot small source span strike strong style sub "
    "summary sup table tbody td template textarea tfoot th thead time title tr "
    "track tt u ul var video wbr"
).replace(" ", "|")
_MARKUP = re.compile(
    rf"<!--[\s\S]*?-->|<!doctype\b[^>]*>|</?(?:{_ELEMENTS})(?=[\s/>])"
    r"""(?:[^<>"']|"[^"]*"|'[^']*')*>""",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Decode HTML entities, remove markup and collapse whitespace."""
    if not isinstance(text, str):
        raise TypeError("Review text must be a string.")
    # Remove literal tags before decoding so entities inside attributes cannot
    # interfere with matching the attribute's surrounding quotes.
    decoded = html.unescape(_MARKUP.sub(" ", text))
    return " ".join(_MARKUP.sub(" ", decoded).split())


def comparison_key(cleaned_text: str) -> str:
    """Ignore case when comparing already cleaned text for duplicates."""
    return cleaned_text.casefold()
