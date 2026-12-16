import json
import re
from pathlib import Path


SITE_DIR = Path(__file__).resolve().parent / "_site"
GROUP_TABLE = re.compile(
    r'(<template class="marimo-book-precompute-table" data-precompute-group="[^"]+">)'
    r"(.*?)"
    r"(</template>)",
    re.DOTALL,
)
CONTROL_PANEL = '<div class="marimo-book-precompute-controls">'
CONTROL = re.compile(
    r'<div class="marimo-book-precompute-control"'
    r'(?: data-precompute-group="(?P<group>[^"]+)")?'
    r' data-precompute-widget="(?P<widget>[^"]+)"></div>'
)
CONTROLS = re.compile(re.escape(CONTROL_PANEL) + f"((?:{CONTROL.pattern})+)</div>")
REACTIVE_CELL = re.compile(
    r'<div class="marimo-book-precompute-cell" data-precompute-cell="\d+"'
    r' data-precompute-(?P<kind>group|widget)="(?P<name>[^"]+)"[^>]*>'
)


def compact_group_keys(match: re.Match[str]) -> str:
    table = json.loads(match[2])
    compact = {
        json.dumps(json.loads(key), separators=(",", ":"), ensure_ascii=False): value
        for key, value in table.items()
    }
    if compact == table and "&" not in match[2]:
        return match[0]
    # Browsers decode entities in <template> before JSON.parse sees the text.
    # Keep nested widget attributes such as &quot; intact until the HTML swap.
    payload = (
        json.dumps(compact, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace("&", r"\u0026")
    )
    return match[1] + payload + match[3]


def place_controls_near_outputs(page: str) -> str:
    panel = CONTROLS.search(page)
    if panel is None or CONTROLS.search(page, panel.end()) is not None:
        return page

    controls = {}
    for mount in CONTROL.finditer(panel[1]):
        kind = "group" if mount["group"] is not None else "widget"
        controls.setdefault((kind, mount[kind]), []).append(mount[0])

    if len(controls) < 2:
        return page

    placements = {}
    for cell in REACTIVE_CELL.finditer(page):
        mounts = controls.pop((cell["kind"], cell["name"]), None)
        if mounts:
            placements[cell.start()] = CONTROL_PANEL + "".join(mounts) + "</div>\n\n"
    if controls:
        return page

    placements[panel.start()] = ""
    for position, replacement in sorted(placements.items(), reverse=True):
        end = panel.end() if position == panel.start() else position
        page = page[:position] + replacement + page[end:]
    return page


if __name__ == "__main__":
    if not SITE_DIR.is_dir():
        raise FileNotFoundError("Build the book before running this script.")

    for page in SITE_DIR.rglob("*.html"):
        original = page.read_text(encoding="utf-8")
        updated = place_controls_near_outputs(GROUP_TABLE.sub(compact_group_keys, original))
        if updated != original:
            page.write_text(updated, encoding="utf-8")
            print(f"Fixed precompute HTML in {page.relative_to(SITE_DIR)}")
