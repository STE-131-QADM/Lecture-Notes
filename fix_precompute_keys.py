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


def compact_group_keys(match: re.Match[str]) -> str:
    table = json.loads(match[2])
    compact = {
        json.dumps(json.loads(key), separators=(",", ":"), ensure_ascii=False): value
        for key, value in table.items()
    }
    if compact == table:
        return match[0]
    payload = json.dumps(compact, separators=(",", ":")).replace("<", r"\u003c")
    return match[1] + payload + match[3]


if __name__ == "__main__":
    if not SITE_DIR.is_dir():
        raise FileNotFoundError("Build the book before running this script.")

    for page in SITE_DIR.rglob("*.html"):
        original = page.read_text(encoding="utf-8")
        updated = GROUP_TABLE.sub(compact_group_keys, original)
        if updated != original:
            page.write_text(updated, encoding="utf-8")
            print(f"Fixed precompute keys in {page.relative_to(SITE_DIR)}")
