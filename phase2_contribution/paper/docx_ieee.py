"""Small helpers that lay out a two-column, IEEE-style conference paper with python-docx.

Formatting rules for this project: every piece of text is black, there is no header or
footer, and tables have borders only (no shading).
"""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BLACK = RGBColor(0, 0, 0)
FONT = "Times New Roman"
COL_W_CM = 8.7


def _cols(section, n, space_cm=0.42):
    sp = section._sectPr
    for old in sp.findall(qn("w:cols")):
        sp.remove(old)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(space_cm * 567)))
    sp.append(cols)


class Paper:
    def __init__(self):
        self.doc = Document()
        s = self.doc.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.top_margin, s.bottom_margin = Cm(1.9), Cm(2.5)
        s.left_margin = s.right_margin = Cm(1.6)
        _cols(s, 1)
        for name in ["Normal", "Caption"]:
            st = self.doc.styles[name]
            st.font.name, st.font.color.rgb = FONT, BLACK
            st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        n = self.doc.styles["Normal"]
        n.font.size = Pt(10)
        n.paragraph_format.space_after = Pt(0)
        n.paragraph_format.space_before = Pt(0)
        n.paragraph_format.line_spacing = 1.0
        self.fig_no = 0
        self.tab_no = 0

    # basic text ------------------------------------------------------------------------
    def p(self, text="", bold=False, italic=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
          indent=True, after=0, before=0):
        par = self.doc.add_paragraph()
        par.alignment = align
        pf = par.paragraph_format
        pf.first_line_indent = Cm(0.35) if indent else None
        pf.space_after, pf.space_before = Pt(after), Pt(before)
        if text:
            self.run(par, text, bold, italic, size)
        return par

    def run(self, par, text, bold=False, italic=False, size=None):
        r = par.add_run(text)
        r.bold, r.italic = bold, italic
        r.font.color.rgb = BLACK
        r.font.name = FONT
        if size:
            r.font.size = Pt(size)
        return r

    def rich(self, parts, indent=True, after=0, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        """parts: list of (text, style) with style in '', 'b', 'i', 'bi'."""
        par = self.p(indent=indent, after=after, align=align)
        for text, st in parts:
            self.run(par, text, bold="b" in st, italic="i" in st)
        return par

    # structure -----------------------------------------------------------------------
    def title_block(self, title, authors, affiliation, contact):
        self.p(title, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=10)
        self.p(authors, size=11, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=2)
        self.p(affiliation, italic=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
               after=2)
        self.p(contact, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=12)
        sec = self.doc.add_section(WD_SECTION.CONTINUOUS)
        _cols(sec, 2)

    def abstract(self, text, keywords):
        self.rich([("Abstract: ", "bi"), (text, "b")], indent=False, after=6)
        self.rich([("Index Terms: ", "bi"), (keywords, "i")], indent=False, after=8)

    def heading(self, roman, text):
        par = self.p(f"{roman}. {text.upper()}", size=10, align=WD_ALIGN_PARAGRAPH.CENTER,
                     indent=False, before=8, after=4)
        par.paragraph_format.keep_with_next = True
        return par

    def subheading(self, letter, text):
        par = self.p(f"{letter}. {text}", italic=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                     indent=False, before=4, after=2)
        par.paragraph_format.keep_with_next = True
        return par

    def bullets(self, items, numbered=False):
        for i, t in enumerate(items, 1):
            par = self.p(indent=False)
            pf = par.paragraph_format
            pf.left_indent, pf.first_line_indent = Cm(0.5), Cm(-0.4)
            self.run(par, (f"{i}) " if numbered else "• ") + t)

    def equation(self, text, number):
        par = self.p(indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=3)
        self.run(par, text, italic=True)
        self.run(par, f"     ({number})")

    def figure(self, path, caption, width_cm=COL_W_CM):
        self.fig_no += 1
        self.doc.add_picture(str(path), width=Cm(width_cm))
        pic = self.doc.paragraphs[-1]
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.keep_with_next = True
        pic.paragraph_format.space_before = Pt(4)
        cap = self.p(indent=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6)
        self.run(cap, f"Fig. {self.fig_no}. ", size=8)
        self.run(cap, caption, size=8)
        return self.fig_no

    def table(self, caption, header, rows, widths_cm=None, size=7.5):
        self.tab_no += 1
        cap = self.p(indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3)
        self.run(cap, f"TABLE {self._roman(self.tab_no)}", size=8)
        cap.paragraph_format.keep_with_next = True
        cap2 = self.p(caption.upper(), size=7, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                      after=3)
        cap2.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            self._cell(t.rows[0].cells[i], h, True, size)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                self._cell(cells[i], str(v), False, size)
        for row in t.rows[:-1]:
            for c in row.cells:
                for cp in c.paragraphs:
                    cp.paragraph_format.keep_with_next = True
        widths_cm = widths_cm or [COL_W_CM / len(header)] * len(header)
        self._fix_widths(t, widths_cm)
        self.p(after=4)
        return self.tab_no

    @staticmethod
    def _fix_widths(t, widths_cm):
        """Fixed layout with explicit grid widths, so the table never spills out of its column."""
        t.autofit = False
        tblPr = t._tbl.tblPr
        for tag in ("w:tblW", "w:tblLayout", "w:tblInd"):
            for old in tblPr.findall(qn(tag)):
                tblPr.remove(old)
        tw = OxmlElement("w:tblW")
        tw.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
        tw.set(qn("w:type"), "dxa")
        tblPr.append(tw)
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        tblPr.append(lay)
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(w * 567)))
        for row in t.rows:
            for i, w in enumerate(widths_cm):
                row.cells[i].width = Cm(w)
        # small cell margins so narrow columns keep their text
        mar = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:w"), "57")
            e.set(qn("w:type"), "dxa")
            mar.append(e)
        tblPr.append(mar)

    def _cell(self, cell, text, bold, size):
        cell.text = ""
        par = cell.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = par.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.color.rgb = BLACK
        r.font.name = FONT

    def references(self, refs):
        for i, r in enumerate(refs, 1):
            par = self.p(indent=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            pf = par.paragraph_format
            pf.left_indent, pf.first_line_indent = Cm(0.6), Cm(-0.6)
            self.run(par, f"[{i}]\t{r}", size=8)
            pf.tab_stops.add_tab_stop(Cm(0.6))

    @staticmethod
    def _roman(n):
        vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
        out = ""
        for v, s in vals:
            while n >= v:
                out += s
                n -= v
        return out

    def save(self, path):
        self.doc.save(path)
