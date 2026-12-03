"""Apply six targeted regression fixes in ACOT. Run from the repository root.

Does not modify model-call contracts, skip tests, change assertions, or require network.
Backups are written beside changed files with a .before_regression_fix suffix.
"""
from pathlib import Path
import ast
import argparse
import re
import shutil

ROOT = Path.cwd()
OLD_DATE = '    if calendar_only or (not understood and _DATE_ONLY_ASK.search(question or "") and not _DATA_WORDS.search(question or "")):'
NEW_DATE = '''    if calendar_only or (not metric and _DATE_ONLY_ASK.search(question or "")
                         and not _DATA_WORDS.search(question or "")):'''


def replace_once(source, old, new, path):
    if new in source and old not in source:
        return source
    if source.count(old) != 1:
        raise ValueError(f"{path}: expected exactly one matching source line; no files changed")
    return source.replace(old, new, 1)


def patch_stubs(source, path, parents, stub):
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for parent in parents:
        scopes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == parent]
        if len(scopes) != 1:
            raise ValueError(f"{path}: expected one {parent}; no files changed")
        stubs = [n for n in ast.walk(scopes[0]) if isinstance(n, ast.AsyncFunctionDef) and n.name == stub]
        if len(stubs) != 1:
            raise ValueError(f"{path}: expected one async {stub} in {parent}; no files changed")
        node = stubs[0]
        if node.args.kwarg or {'input_question', 'semantic_decision'} <= {a.arg for a in node.args.kwonlyargs + node.args.args}:
            continue
        i = node.lineno - 1
        old = f'async def {stub}(question, components):'
        new = f'async def {stub}(question, components, *, semantic_decision=None, input_question=None):'
        if old not in lines[i]:
            raise ValueError(f"{path}: unexpected stub signature at line {i+1}; no files changed")
        lines[i] = lines[i].replace(old, new, 1)
    return ''.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Write changes after validation (default: preview only)')
    args = parser.parse_args()
    changes = {}
    def prepare(relpath, transform):
        path = ROOT / relpath
        # Preserve CRLF or LF as-is and support UTF-8 BOM if present.
        raw = path.read_bytes()
        encoding = 'utf-8-sig' if raw.startswith(b'\xef\xbb\xbf') else 'utf-8'
        original = raw.decode(encoding)
        newline = '\r\n' if '\r\n' in original else '\n'
        normalized = original.replace('\r\n', '\n')
        updated = transform(normalized, relpath)
        ast.parse(updated, filename=relpath)
        if updated != normalized:
            changes[path] = updated.replace('\n', newline).encode(encoding)
            print(f'Will update: {relpath}')
        else:
            print(f'Already compatible: {relpath}')

    try:
        prepare('run.py', lambda s, p: replace_once(s, OLD_DATE, NEW_DATE, p))
        prepare('tests/test_public_answer_language.py', lambda s, p: patch_stubs(s, p, ['test_written_and_spoken_replies_filter_internal_words'], 'prepare'))
        prepare('tests/test_spoken_reply.py', lambda s, p: patch_stubs(s, p, ['_collect', 'test_voice_mode_still_answers_when_spoken_reply_fails'], 'fake_prepare'))
        prepare('tests/test_sales_consistency.py', lambda s, p: replace_once(s, 'text = file.read_text()', 'text = file.read_text(encoding="utf-8")', p))
    except (OSError, ValueError, SyntaxError) as exc:
        raise SystemExit(f'Validation stopped: {exc}') from exc
    if not args.apply:
        print(f'Preview complete: {len(changes)} file(s) would change. Run again with --apply to write.')
        return
    for path in changes:
        backup = path.with_name(path.name + '.before_regression_fix')
        if backup.exists():
            raise SystemExit(f'Backup already exists: {backup}. Inspect it before proceeding. No files changed.')
    for path in changes:
        shutil.copy2(path, path.with_name(path.name + '.before_regression_fix'))
    for path, content in changes.items():
        path.write_bytes(content)
        print(f'Updated: {path.relative_to(ROOT)}')
    print('Complete. Run the six targeted regressions and the existing 17 contextual tests.')


if __name__ == '__main__':
    main()
