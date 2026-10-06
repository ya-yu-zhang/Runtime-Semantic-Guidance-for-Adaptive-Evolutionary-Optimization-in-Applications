"""
Safe Print Utility

Handles Unicode encoding issues on Windows (GBK default encoding).
"""

import sys
import io


def setup_utf8_output():
    """Set standard output to UTF-8 encoding."""
    if sys.stdout.encoding != 'utf-8':
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding='utf-8',
            errors='replace',
            line_buffering=True
        )
    if sys.stderr.encoding != 'utf-8':
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer,
            encoding='utf-8',
            errors='replace',
            line_buffering=True
        )


UNICODE_REPLACEMENTS = {
    '\u2713': '[OK]',
    '\u2717': '[FAIL]',
    '\u26a0': '[WARN]',
    '\u23f3': '[SKIP]',
    '\U0001f527': '[FIX]',
    '\U0001f4dd': '[NOTE]',
    '\u2728': '[NEW]',
    '\U0001f389': '[SUCCESS]',
    '\U0001f680': '[RUN]',
    '\U0001f4ca': '[STATS]',
    '\U0001f50d': '[SEARCH]',
    '\U0001f4a1': '[TIP]',
    '\u2b50': '[STAR]',
    '\U0001f3af': '[TARGET]',
    '\U0001f4c8': '[IMPROVE]',
    '\U0001f3c6': '[BEST]',
    '\U0001f4da': '[DOCS]',
    '\U0001f393': '[RESEARCH]',
    '\U0001f4b5': '[COST]',
    '\u23f0': '[PENDING]',
    '\U0001f511': '[PROGRESS]',
}


def safe_print(*args, **kwargs):
    """Print with automatic Unicode fallback for non-UTF-8 terminals."""
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        new_args = []
        for arg in args:
            if isinstance(arg, str):
                arg = sanitize_unicode(arg)
            new_args.append(arg)
        try:
            print(*new_args, **kwargs)
        except UnicodeEncodeError:
            print(*[str(a).encode('ascii', 'replace').decode() for a in new_args], **kwargs)


def sanitize_unicode(text):
    """Replace Unicode symbols with ASCII equivalents."""
    for unicode_char, ascii_equiv in UNICODE_REPLACEMENTS.items():
        text = text.replace(unicode_char, ascii_equiv)
    return text


def print_safe_header(title, width=70, char='='):
    """Print a formatted header."""
    safe_print(char * width)
    safe_print(title)
    safe_print(char * width)


def print_safe_section(title, width=70, char='-'):
    """Print a formatted section title."""
    safe_print(f"\n{title}")
    safe_print(char * width)
