"""
Keep the static site in public/ in step with the Flask frontend.

The Flask app (templates/ + static/) is the source of truth for the page.
This script rebuilds the copies in public/ from it:

  templates/index.html  ->  public/index.html   (asset paths made relative,
                                                 data-engine="browser",
                                                 TensorFlow.js + inference.js added)
  static/style.css      ->  public/style.css
  static/script.js      ->  public/script.js
  static/site.js        ->  public/site.js
  static/favicon.svg     ->  public/favicon.svg

public/inference.js and public/model/ exist only in public/ and are not touched.

Usage (standard library only, from the repository root):
  python tools/sync_public.py           write public/
  python tools/sync_public.py --check   exit 1 if public/ is out of date
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "templates" / "index.html"
STATIC = ROOT / "static"
PUBLIC = ROOT / "public"
COPIED = ["style.css", "script.js", "site.js", "favicon.svg"]

TFJS_VERSION = "4.22.0"   # must match the converter that wrote public/model/model.json
CDN = "https://cdn.jsdelivr.net/npm/@tensorflow"
BROWSER_SCRIPTS = "\n".join([
    f'  <script src="{CDN}/tfjs@{TFJS_VERSION}/dist/tf.min.js"'
    ' integrity="sha384-vE8hbVJ4lezako5rlvE7bY0BVzWlFhZncPlckrqNwcUQpVtgbENTgZ8TBbnPjZre"'
    ' crossorigin="anonymous" defer></script>',
    f'  <script src="{CDN}/tfjs-backend-wasm@{TFJS_VERSION}/dist/tf-backend-wasm.min.js"'
    ' integrity="sha384-8zJmraBl5B7v26aoZux6x4HhlWKyW2wD1RVC4LUkQxHS99ATPEvmsTL6D44t0Acv"'
    ' crossorigin="anonymous" defer></script>',
    '  <script src="inference.js" defer></script>',
])
MARKER = "  <!-- browser-engine-scripts:"
NOTICE = ("<!-- Generated from templates/index.html by tools/sync_public.py. "
          "Edit the template, then run: python tools/sync_public.py -->")


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"sync_public: expected exactly one {old!r} in {TEMPLATE.name}, "
                         f"found {text.count(old)}")
    return text.replace(old, new)


def build_index() -> bytes:
    # Work on LF text, then write with the template's own line endings, so the
    # output matches however Git checked the files out (core.autocrlf).
    raw = TEMPLATE.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    html = raw.replace("\r\n", "\n")
    if "{{" in html or "{%" in html:
        raise SystemExit("sync_public: templates/index.html uses Jinja; public/ needs plain HTML")

    html = replace_once(html, "<!DOCTYPE html>\n", f"<!DOCTYPE html>\n{NOTICE}\n")
    html = replace_once(html, '<body data-engine="server">', '<body data-engine="browser">')

    lines = html.split("\n")
    marker_lines = [i for i, line in enumerate(lines) if line.startswith(MARKER)]
    if len(marker_lines) != 1:
        raise SystemExit("sync_public: expected one browser-engine-scripts marker in the template")
    lines[marker_lines[0]] = BROWSER_SCRIPTS
    html = "\n".join(lines)

    html = html.replace('href="/static/', 'href="').replace('src="/static/', 'src="')
    if "/static/" in html:
        raise SystemExit("sync_public: a /static/ path is left in public/index.html")
    return html.replace("\n", newline).encode("utf-8")


def wanted() -> dict:
    files = {PUBLIC / "index.html": build_index()}
    for name in COPIED:
        files[PUBLIC / name] = (STATIC / name).read_bytes()
    return files


def main() -> int:
    check = "--check" in sys.argv[1:]
    stale = []
    for path, data in wanted().items():
        current = path.read_bytes() if path.exists() else None
        if current == data:
            continue
        stale.append(path.relative_to(ROOT).as_posix())
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    if check:
        if stale:
            print("public/ is out of date:", ", ".join(stale))
            print("Run: python tools/sync_public.py")
            return 1
        print("public/ is in sync with templates/ and static/")
        return 0
    print("updated: " + ", ".join(stale) if stale else "public/ was already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
