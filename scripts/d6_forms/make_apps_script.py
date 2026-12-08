import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.explainability.d6_responses import map_columns

BLUEPRINT = ROOT / "reports" / "d6_form_blueprint.csv"
MATERIALS = ROOT / "reports" / "d6_participant_materials.md"
TRAINING = ROOT / "outputs" / "d6_training_answers.md"
CARDS = ROOT / "outputs" / "d6_cards"
OUT = ROOT / "outputs" / "d6_forms" / "Code.gs"
TEMPLATE = Path(__file__).with_name("template.gs")


def plain(md: str) -> str:
    out = []
    for line in md.strip().splitlines():
        line = line.replace("**", "").replace("*", "").replace("`", "")
        line = re.sub(r"^- ", "• ", line)
        line = re.sub(r"^(\d+)\. ", r"\1. ", line)
        line = line.strip()
        starts_item = line.startswith("• ") or re.match(r"^\d+\. ", line)
        if out and out[-1] and line and not starts_item:
            out[-1] += " " + line
        else:
            out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def section(md: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}[^\n]*\n(.*?)(?=^---|^## |\Z)", md, re.S | re.M)
    if not m:
        raise ValueError(f"section {heading!r} not found")
    return m.group(1)


def training_answers() -> dict[str, str]:
    md = TRAINING.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"^## (T0\d) — ([^\n]*)\n(.*?)(?=^## |\Z)", md, re.S | re.M):
        out[m.group(1)] = plain(m.group(3))
    if sorted(out) != [f"T0{k}" for k in range(1, 7)]:
        raise ValueError(f"training answers incomplete: {sorted(out)}")
    return out


def items() -> list[dict]:
    b = pd.read_csv(BLUEPRINT, dtype=str, keep_default_na=False)
    rows = []
    for r in b.itertuples():
        rows.append({"section": re.sub(r"^\d+ ", "", r.section), "id": r.question_id,
                     "title": r.question_title, "type": r.type, "options": r.options,
                     "required": r.required == "Yes", "image": r.image, "notes": r.notes})
    return rows


def simulated_header(rows: list[dict]) -> list[str]:
    cols = ["Timestamp"]
    for r in rows:
        if r["type"] == "Title and description":
            continue
        if r["type"] == "Multiple choice grid":
            grid_rows = r["options"].split(";")[0].replace("Rows:", "").strip().split("|")
            cols += [f"{r['title']} [{g.strip()}]" for g in grid_rows]
        else:
            cols.append(r["title"])
    return cols


def main() -> None:
    rows = items()
    map_columns(simulated_header(rows), sample=False)
    missing = [f"G{g}_{p:02d}.png" for g in range(1, 7) for p in range(1, 25)
               if not (CARDS / f"G{g}_{p:02d}.png").exists()]
    missing += [f"TRAIN_0{k}.png" for k in range(1, 7) if not (CARDS / f"TRAIN_0{k}.png").exists()]
    if missing:
        raise SystemExit(f"missing card images: {missing}")
    md = MATERIALS.read_text(encoding="utf-8")
    info = plain(section(md, "Information sheet"))
    info = re.sub(r"Contact\..*$", "Contact. {{CONTACT}}", info, flags=re.S)
    data = {"items": rows, "info": info, "briefing": plain(section(md, "Briefing")),
            "training": training_answers()}
    gs = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(gs, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} blueprint items; export header verified against the parser)")


if __name__ == "__main__":
    main()
