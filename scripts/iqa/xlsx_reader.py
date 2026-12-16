"""
Minimal pure-stdlib XLSX reader supporting multi-sheet workbooks without openpyxl.

Handles shared strings (`t="s"`), inline strings (`t="inlineStr"`), formulas/numeric cells,
and sparse column references (`A1`, `C4`, `AA10`) accurately.
"""

from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _col_ref_to_index(cell_ref: str) -> int:
    """Convert Excel cell reference prefix (e.g. 'AA12' -> 26) to 0-based column index."""
    col_idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return max(0, col_idx - 1)


def read_xlsx_sheets(xlsx_path: str | Path) -> dict[str, list[dict[str, str]]]:
    """
    Parse every worksheet in an `.xlsx` file into `{sheet_name: [row_dict, ...]}`.

    Empty trailing rows are omitted. Missing trailing cells default to `""`.
    """
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{{{_MAIN_NS}}}si"):
                shared_strings.append("".join(si.itertext()))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))

        rid_to_target: dict[str, str] = {}
        for rel in rels_root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
            rid = rel.get("Id", "")
            target = rel.get("Target", "").lstrip("/")
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            rid_to_target[rid] = target

        sheets_out: dict[str, list[dict[str, str]]] = {}
        for sheet_el in wb_root.findall(f".//{{{_MAIN_NS}}}sheet"):
            name = sheet_el.get("name", "Sheet")
            rid = sheet_el.get(f"{{{_REL_NS}}}id", "")
            target = rid_to_target.get(rid)
            if not target or target not in zf.namelist():
                continue

            ws_root = ET.fromstring(zf.read(target))
            raw_rows: list[list[str]] = []
            for row_el in ws_root.findall(f".//{{{_MAIN_NS}}}row"):
                cells_map: dict[int, str] = {}
                max_col = -1
                seq_col = 0
                for c_el in row_el.findall(f"{{{_MAIN_NS}}}c"):
                    ref = c_el.get("r", "")
                    col_idx = _col_ref_to_index(ref) if ref else seq_col
                    seq_col = col_idx + 1
                    max_col = max(max_col, col_idx)

                    cell_type = c_el.get("t", "")
                    if cell_type == "inlineStr":
                        is_el = c_el.find(f"{{{_MAIN_NS}}}is")
                        val = "".join(is_el.itertext()) if is_el is not None else ""
                    else:
                        v_el = c_el.find(f"{{{_MAIN_NS}}}v")
                        val = v_el.text if (v_el is not None and v_el.text is not None) else ""
                        if cell_type == "s" and val != "":
                            val = shared_strings[int(val)]
                    cells_map[col_idx] = val

                if max_col < 0:
                    continue
                row_vals = [cells_map.get(i, "") for i in range(max_col + 1)]
                if any(v != "" for v in row_vals):
                    raw_rows.append(row_vals)

            if not raw_rows:
                sheets_out[name] = []
                continue

            headers = [h.strip() for h in raw_rows[0]]
            records: list[dict[str, str]] = []
            for vals in raw_rows[1:]:
                rec = {
                    headers[i]: (vals[i].strip() if i < len(vals) else "")
                    for i in range(len(headers))
                    if headers[i] != ""
                }
                if any(v != "" for v in rec.values()):
                    records.append(rec)
            sheets_out[name] = records

    return sheets_out
