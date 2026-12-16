"""Named values from values.json, filled into LaTeX or text templates.

A placeholder has the form <<key>>, <<key:format>>, <<key|transform>> or
<<key|transform:format>>. key is a name in values.json (written by
sensordrop.results); format is a Python format specification such as .3f, .1f
or ,d; transforms, applied in order before formatting, are
  abs    absolute value
  neg    sign reversed
  pct    multiplied by 100
  label  display name of a model or variant
Every placeholder must name a known value that is not missing. The script stops
before writing anything if a key is unknown, a value is missing or a format does
not apply, and it checks that every placeholder was replaced exactly once and
that no placeholder is left in the output. It prints the number of placeholders
and keys per file.

Usage: python -m sensordrop.fill --values values.json --out <folder> template.tex [template ...]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .tables import HELD_OUT_LABELS, MODEL_LABELS, VARIANT_LABELS

PLACEHOLDER = re.compile(r"<<([A-Za-z0-9_.\-/]+)((?:\|[a-z]+)*)(?::([^<>]+))?>>")
TRANSFORMS = {
    "abs": abs,
    "neg": lambda v: -v,
    "pct": lambda v: 100.0 * v,
    "label": lambda v: MODEL_LABELS.get(v, VARIANT_LABELS.get(v, HELD_OUT_LABELS.get(v, v))),
}


def render(key: str, transforms: str, spec: str | None, values: dict) -> str:
    if key not in values:
        raise KeyError(f"unknown key {key}")
    value = values[key]
    if value is None:
        raise ValueError(f"{key} has no value")
    for name in [t for t in transforms.split("|") if t]:
        if name not in TRANSFORMS:
            raise ValueError(f"unknown transform {name} in <<{key}{transforms}>>")
        value = TRANSFORMS[name](value)
    if spec is None:
        return str(value)
    try:
        return format(value, spec)
    except (TypeError, ValueError) as error:
        raise ValueError(f"format {spec} does not apply to {key} = {value!r}: {error}") from None


def fill(text: str, values: dict) -> tuple[str, int, set, list[str]]:
    """The filled text, the number of placeholders, the keys used and the errors found."""
    errors: list[str] = []
    keys: set = set()
    count = 0

    def replace(match: re.Match) -> str:
        nonlocal count
        count += 1
        keys.add(match.group(1))
        try:
            return render(match.group(1), match.group(2), match.group(3), values)
        except (KeyError, ValueError) as error:
            errors.append(f"{match.group(0)}: {error.args[0]}")
            return match.group(0)

    filled, replaced = PLACEHOLDER.subn(replace, text)
    if replaced != count:
        errors.append(f"{count} placeholders found but {replaced} replaced")
    if not errors:
        left = [m.group(0) for m in re.finditer(r"<<[^<>]*>>", filled)]
        if left:
            errors.append(f"placeholders left after filling: {', '.join(sorted(set(left)))}")
    return filled, count, keys, errors


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--values", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="folder for the filled files")
    parser.add_argument("templates", type=Path, nargs="+")
    args = parser.parse_args(argv)
    values = json.loads(args.values.read_text(encoding="utf-8"))
    results, failures = [], []
    for template in args.templates:
        if template.resolve().parent == args.out.resolve():
            raise SystemExit(f"{template}: the output folder must differ from the template's folder")
        filled, count, keys, errors = fill(template.read_text(encoding="utf-8"), values)
        results.append((template, filled, count, keys))
        failures += [f"{template.name}: {e}" for e in errors]
    if failures:
        raise SystemExit("nothing written:\n" + "\n".join(failures))
    args.out.mkdir(parents=True, exist_ok=True)
    for template, filled, count, keys in results:
        (args.out / template.name).write_text(filled, encoding="utf-8")
        print(f"{template.name}: {count} placeholders, {len(keys)} keys")


if __name__ == "__main__":
    main()
