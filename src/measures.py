"""Turn powerbi/measures.dax into a TMDL script that adds every measure in one go.

Run from the project folder:
    python src/measures.py

Writes powerbi/measures.tmdl: paste it into Power BI's TMDL view and Apply. It adds
each measure to the Measure table with its number format.
"""
from __future__ import annotations

import re

from common import ROOT

SRC = ROOT / "powerbi" / "measures.dax"
FORMATS = {  # wording in measures.dax -> Power BI format string
    "Whole number": "#,0", "Decimal, 0 places": "#,0", "Decimal, 1 place": "#,0.0",
    "Decimal, 2 places": "#,0.00", "Percentage, 0 places": "0%",
}


def parse() -> list[tuple[str, list[str], str]]:
    measures, name, expr = [], None, []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if line.startswith("// Format:"):
            fmt = next((v for k, v in FORMATS.items() if line[len("// Format:"):].strip().startswith(k)), "#,0.0")
            measures.append((name, [e for e in expr if e.strip()], fmt))
            name, expr = None, []
        elif line.startswith("//") or (name is None and not line.strip()):
            continue
        elif name is None:
            m = re.match(r"^(.+?) =\s*(.*)$", line)
            name, expr = m.group(1).strip(), [m.group(2)] if m.group(2) else []
        else:
            expr.append(line)
    return measures


def main() -> int:
    measures = parse()
    tmdl = ["createOrReplace", "", "\tref table Measure", ""]
    for name, expr, fmt in measures:
        if len(expr) == 1:
            tmdl.append(f"\t\tmeasure '{name}' = {expr[0].strip()}")
        else:
            tmdl.append(f"\t\tmeasure '{name}' =")
            tmdl += [f"\t\t\t\t{e.strip()}" for e in expr]
        tmdl += [f"\t\t\tformatString: {fmt}", ""]
    (ROOT / "powerbi" / "measures.tmdl").write_text("\n".join(tmdl), encoding="utf-8")
    print(f"{len(measures)} measures written to powerbi/measures.tmdl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
