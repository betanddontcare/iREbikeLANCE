"""
Writing files that other processes may read at the same time.
"""

import json
import os
import time


def write_at_once(path, content):
    """Replace a file so that nobody ever reads half of it. The content is text or bytes."""
    kind = {'mode': 'wb'} if isinstance(content, bytes) else {'mode': 'w', 'encoding': 'utf-8'}
    with open(f'{path}.new', **kind) as file:
        file.write(content)
    for attempt in range(20):
        try:
            return os.replace(f'{path}.new', path)
        except PermissionError:  # on Windows, when somebody is reading the file just now
            if attempt == 19:
                raise
            time.sleep(0.05)


def write_json(path, data):
    write_at_once(path, json.dumps(data, indent=2))


def read_json(path):
    """Content of a JSON file, or None when there is no such file or it is broken."""
    try:
        with open(path, encoding='utf-8') as file:
            return json.load(file)
    except (OSError, ValueError):
        return None
