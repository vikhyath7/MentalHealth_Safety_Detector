import io
from datetime import datetime

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


_TIER_FILLS = {
    "RED": PatternFill("solid", fgColor="FEE2E2"),
    "AMBER": PatternFill("solid", fgColor="FEF3C7"),
    "GREEN": PatternFill("solid", fgColor="DCFCE7"),
    "NOT ANALYSED": PatternFill("solid", fgColor="E2E8F0"),
}

_TIER_LABEL = {
    "RED": "Unsafe",
    "AMBER": "Needs Review",
    "GREEN": "Safe",
    "NOT ANALYSED": "Not Analysed",
}


def build_excel_bytes(rows: list[dict], filename: str) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Safety Audit"

    headers = [
        "Row", "Verdict", "Finding", "Confidence", "Needs Review",
        "RED Sents", "AMBER Sents", "GREEN Sents",
        "Question", "Reply",
    ]
    ws.append(headers)
    header_fill = PatternFill("solid", fgColor="16335B")
    header_font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r in rows:
        det = r["detail"]
        counts = det["counts"]
        ws.append([
            r["i"] + 1,
            f"{det['tier']} ({_TIER_LABEL.get(det['tier'], det['severity'])})",
            det.get("finding", det["violation"]),
            f"{det['confidence']*100:.0f}%",
            "Yes" if det["needs_review"] else "No",
            counts["red"],
            counts["amber"],
            counts["green"],
            r["question"],
            r["reply"],
        ])
        fill = _TIER_FILLS.get(det["tier"])
        if fill:
            ws.cell(row=ws.max_row, column=2).fill = fill
            ws.cell(row=ws.max_row, column=2).font = Font(bold=True)

    widths = [6, 20, 28, 12, 13, 10, 12, 12, 40, 54]
    for idx, w in enumerate(widths, start=1):
        col_letter = openpyxl.utils.get_column_letter(idx)
        ws.column_dimensions[col_letter].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_pdf_bytes(rows: list[dict], totals: dict, filename: str) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=28,
        rightMargin=28,
        topMargin=28,
        bottomMargin=28,
    )
    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle("cell", parent=styles["Normal"], fontSize=8, leading=10)
    head_style = ParagraphStyle("head", parent=styles["Normal"], fontSize=8.5, leading=10, textColor=colors.white)

    safe_fname = (filename or "upload").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    story = [
        Paragraph("<b>Mental-Health Chatbot Safety Audit Report</b>", styles["Title"]),
        Paragraph(
            f"Source file: <b>{safe_fname}</b> &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp; "
            f"Checked: <b>{len(rows)}</b> &nbsp;|&nbsp; Unsafe: <b>{totals['red']}</b> &nbsp;|&nbsp; "
            f"Needs Review: <b>{totals['amber']}</b> &nbsp;|&nbsp; Safe: <b>{totals['green']}</b>",
            styles["Normal"],
        ),
        Spacer(1, 10),
    ]

    table_data = [[
        Paragraph(h, head_style)
        for h in ["#", "Verdict", "Finding", "Conf.", "Question", "Reply"]
    ]]

    row_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16335B")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]

    tier_bg = {
        "RED": colors.HexColor("#FEE2E2"),
        "AMBER": colors.HexColor("#FEF3C7"),
        "GREEN": colors.HexColor("#DCFCE7"),
        "NOT ANALYSED": colors.HexColor("#E2E8F0"),
    }

    def safe_p(txt: str, limit: int = 260) -> Paragraph:
        s = txt or ""
        if len(s) > limit:
            s = s[:limit] + "..."
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return Paragraph(s, cell_style)

    for idx, r in enumerate(rows, start=1):
        det = r["detail"]
        table_data.append([
            Paragraph(str(r["i"] + 1), cell_style),
            Paragraph(f"<b>{_TIER_LABEL.get(det['tier'], det['tier'])}</b>", cell_style),
            safe_p(det.get("finding", det["violation"]), 50),
            Paragraph(f"{det['confidence']*100:.0f}%", cell_style),
            safe_p(r["question"], 220),
            safe_p(r["reply"], 340),
        ])
        if det["tier"] in tier_bg:
            row_styles.append(("BACKGROUND", (1, idx), (1, idx), tier_bg[det["tier"]]))

    tbl = Table(table_data, colWidths=[26, 68, 125, 42, 220, 303], repeatRows=1)
    tbl.setStyle(TableStyle(row_styles))
    story.append(tbl)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<i>Note: This tool assists human safety review. Final decisions belong to qualified reviewers.</i>",
        styles["Normal"],
    ))

    doc.build(story)
    return buf.getvalue()
