"""Generate sample reference documents for DOCX, PPTX, and XLSX templates."""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import pptx
from pptx.util import Inches as PptxInches, Pt as PptxPt
from pptx.dml.color import RGBColor as PptxRGBColor
from pptx.enum.text import PP_ALIGN
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

os.makedirs("samples", exist_ok=True)

# 1. Generate sample DOCX
doc = docx.Document()
section = doc.sections[0]
section.top_margin = Inches(1.0)
section.bottom_margin = Inches(1.0)
section.left_margin = Inches(1.0)
section.right_margin = Inches(1.0)

# Header
header = section.header
hp = header.paragraphs[0]
hp.text = "Acme Corp | Enterprise Template"
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT

# Title
title_p = doc.add_paragraph()
title_run = title_p.add_run("Executive Quarterly Strategy Report")
title_run.font.name = "Calibri"
title_run.font.size = Pt(24)
title_run.font.bold = True
title_run.font.color.rgb = RGBColor(31, 78, 121)

# Subtitle
sub_p = doc.add_paragraph()
sub_run = sub_p.add_run("Confidential Business Review & Financial Outlook")
sub_run.font.name = "Calibri"
sub_run.font.size = Pt(13)
sub_run.font.italic = True
sub_run.font.color.rgb = RGBColor(89, 89, 89)

# Heading 1
h1 = doc.add_heading(level=1)
h1_run = h1.add_run("1. Executive Summary")
h1_run.font.name = "Calibri"
h1_run.font.color.rgb = RGBColor(31, 78, 121)

p1 = doc.add_paragraph("This document outlines core strategic priorities, financial KPIs, and technical milestones for Q4. Market traction has increased by 38% year-over-year, supported by enterprise adoption.")

# Table
table = doc.add_table(rows=3, cols=3)
table.style = 'Light Shading Accent 1'
headers = ["Department", "Q3 Performance", "Target Q4"]
data = [
    ["Product Engineering", "94% on-time delivery", "98% sprint velocity"],
    ["Global Sales", "$14.2M ARR (+24%)", "$18.0M Target ARR"]
]
for col_idx, text in enumerate(headers):
    cell = table.cell(0, col_idx)
    cell.text = text
    for p in cell.paragraphs:
        for r in p.runs:
            r.font.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)

for row_idx, row_data in enumerate(data):
    for col_idx, text in enumerate(row_data):
        table.cell(row_idx + 1, col_idx).text = text

doc.save("samples/sample_template.docx")
print("Saved samples/sample_template.docx")


# 2. Generate sample PPTX
prs = pptx.Presentation()
prs.slide_width = PptxInches(13.333)
prs.slide_height = PptxInches(7.5)
blank_layout = prs.slide_layouts[6]

# Slide 1: Title
slide1 = prs.slides.add_slide(blank_layout)
# Background banner shape
bg = slide1.shapes.add_shape(1, 0, 0, PptxInches(13.333), PptxInches(7.5)) # 1 is msoShapeRectangle
bg.fill.solid()
bg.fill.fore_color.rgb = PptxRGBColor(24, 43, 73)
bg.line.fill.background()

tb = slide1.shapes.add_textbox(PptxInches(1.0), PptxInches(2.5), PptxInches(11.333), PptxInches(2.0))
tf = tb.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "RAG DocGen Agent 2026"
p.font.size = PptxPt(40)
p.font.bold = True
p.font.color.rgb = PptxRGBColor(255, 255, 255)

p2 = tf.add_paragraph()
p2.text = "AI-Driven Document Intelligence Agent"
p2.font.size = PptxPt(20)
p2.font.color.rgb = PptxRGBColor(180, 200, 230)

# Slide 2: Content Slide
slide2 = prs.slides.add_slide(blank_layout)
# Title Box
tb_s2 = slide2.shapes.add_textbox(PptxInches(1.0), PptxInches(0.8), PptxInches(11.333), PptxInches(1.0))
p_s2 = tb_s2.text_frame.paragraphs[0]
p_s2.text = "Key Strategic Pillars"
p_s2.font.size = PptxPt(32)
p_s2.font.bold = True
p_s2.font.color.rgb = PptxRGBColor(24, 43, 73)

# 2 Column Cards
for i, (title, desc) in enumerate([
    ("Autonomous Agents", "LangGraph multi-agent coordination with deterministic routing and guardrails."),
    ("Context-Aware RAG", "Pinecone vector retrieval grounded strictly on verified enterprise documents.")
]):
    left = PptxInches(1.0 + i * 5.8)
    card = slide2.shapes.add_shape(1, left, PptxInches(2.2), PptxInches(5.4), PptxInches(3.8))
    card.fill.solid()
    card.fill.fore_color.rgb = PptxRGBColor(244, 247, 252)
    card.line.color.rgb = PptxRGBColor(200, 215, 235)
    
    ctf = card.text_frame
    ctf.word_wrap = True
    cp1 = ctf.paragraphs[0]
    cp1.text = title
    cp1.font.size = PptxPt(22)
    cp1.font.bold = True
    cp1.font.color.rgb = PptxRGBColor(24, 43, 73)
    
    cp2 = ctf.add_paragraph()
    cp2.text = desc
    cp2.font.size = PptxPt(15)
    cp2.font.color.rgb = PptxRGBColor(80, 90, 105)

prs.save("samples/sample_template.pptx")
print("Saved samples/sample_template.pptx")


# 3. Generate sample XLSX
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Financial Summary"

headers = ["Period", "Revenue ($M)", "Gross Profit ($M)", "EBITDA ($M)", "Growth YoY (%)"]
data = [
    ["Q1 2026", 12.4, 8.9, 3.2, 0.28],
    ["Q2 2026", 14.1, 10.2, 3.8, 0.32],
    ["Q3 2026", 16.8, 12.5, 4.9, 0.35],
    ["Q4 2026 (Est.)", 19.5, 14.8, 6.1, 0.41],
]

header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
thin_border = Border(
    left=Side(style='thin', color='D9D9D9'),
    right=Side(style='thin', color='D9D9D9'),
    top=Side(style='thin', color='D9D9D9'),
    bottom=Side(style='thin', color='D9D9D9')
)

for col_num, header in enumerate(headers, 1):
    cell = ws.cell(row=1, column=col_num, value=header)
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cell.border = thin_border

for row_idx, row_data in enumerate(data, 2):
    for col_idx, val in enumerate(row_data, 1):
        cell = ws.cell(row=row_idx, column=col_idx, value=val)
        cell.border = thin_border
        cell.font = Font(name="Calibri", size=10)
        if isinstance(val, float) and col_idx == 5:
            cell.number_format = '0.0%'
            cell.alignment = Alignment(horizontal="right")
        elif isinstance(val, (int, float)):
            cell.number_format = '$#,##0.0'
            cell.alignment = Alignment(horizontal="right")
        else:
            cell.alignment = Alignment(horizontal="left")

for col in ws.columns:
    max_len = max(len(str(cell.value or '')) for cell in col)
    col_letter = openpyxl.utils.get_column_letter(col[0].column)
    ws.column_dimensions[col_letter].width = max(max_len + 4, 14)

wb.save("samples/sample_template.xlsx")
print("Saved samples/sample_template.xlsx")
