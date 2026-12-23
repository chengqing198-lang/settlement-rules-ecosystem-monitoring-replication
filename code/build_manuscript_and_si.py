"""Compile the English manuscript and supplement from their Markdown sources."""
import argparse
import json
import os
from pathlib import Path
import re
from functools import lru_cache
from html import escape
from io import BytesIO
from zipfile import ZipFile

import pymupdf
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor
from lxml import etree

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
AUDIT = ROOT / "audit"
WIDTH = Inches(159.2 / 25.4)
STEMS = {"Main_Manuscript": "main", "Supplementary_Information": "si"}
CODE = chr(96)
SYMBOLS = dict(zip(
    "alpha approx cdot cup Delta dots downarrow equiv ge in kappa lambda le mid mu neq Omega phi pi rho rightarrow sigma subseteq tau theta times to uparrow varepsilon".split(),
    "α ≈ · ∪ Δ … ↓ ≡ ≥ ∈ κ λ ≤ | μ ≠ Ω φ π ρ → σ ⊆ τ θ × → ↑ ε".split(),
))
PROHIBITED = re.compile(
    "|".join(map(re.escape, (
        "Co" "dex", "Anti" "gravity", "gpt" "-6", "Prose" "Shield",
        "Holo" "Cadence", "0.00" " CU", "work" "_m", "work" "_figs",
    ))) + r"|(?<![A-Za-z])[A-Za-z]:[\\/]", re.I,
)
RAW_MATH = re.compile(r"\\[A-Za-z]+|\$\$|\?\?\?|\ufffd")
CORRUPTED_GLYPHS = re.compile(
    r"[\u1d00-\u1dff\u2100-\u214f\ue000-\uf8ff\ufffd"
    r"\U0001d400-\U0001d7ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]"
)


def require_clean(text, origin, rendered=False):
    match = PROHIBITED.search(text) or (rendered and RAW_MATH.search(text))
    if match:
        raise ValueError(f"Disallowed content in {origin}: {match.group()!r}")


def markdown_tokens(text):
    """Recognize the source's inline conventions, including literal currency."""
    cursor = plain = 0
    while cursor < len(text):
        kind = None
        end = cursor + 1
        char = text[cursor]
        if char == "$":
            stop = text.find("$", end)
            value = text[end:stop]
            if (stop > end and value == value.strip() and CODE not in value
                and not re.search(r"[\w}]", text[stop+1:stop+2])
                and not re.search(r"\d(?:[kK]|\s+[A-Za-z]{2,})", value)
                and not re.search(r"[A-Za-z]{2,}\s+[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+(?:\{[^{}]*\})?", "", value))
                and (re.fullmatch(r"(?:[A-Za-z]|[+-]?\d+(?:[.,]\d+)*%?)", value)
                     or re.fullmatch(r"\|[A-Za-z]\|", value)
                     or re.search(r"[_^\\=<>+()]", value))):
                kind, end = "math", stop + 1
        elif char in (CODE, "*"):
            marker = "**" if text.startswith("**", cursor) else char
            # A math superscript inside an italic span is not its closing marker.
            stop = cursor + len(marker)
            while (stop := text.find(marker, stop)) != -1 and text[stop-1] == "^":
                stop += len(marker)
            if stop > cursor + len(marker):
                kind = {CODE: "code", "*": "italic", "**": "bold"}[marker]
                value, end = text[cursor + len(marker):stop], stop + len(marker)
        if kind:
            if plain < cursor:
                yield "text", text[plain:cursor]
            yield kind, value
            plain = cursor = end
        else:
            cursor += 1
    if plain < len(text):
        yield "text", text[plain:]


def math_runs(source):
    tokens = iter(re.findall(r"\\[A-Za-z]+|\\.|.", source))

    def group():
        token = next(tokens)
        return list(sequence("}")) if token == "{" else list(atom(token))

    def atom(token):
        if token in "^_":
            yield from ((s, token, style) for s, _, style in group())
        elif token == "{":
            yield from sequence("}")
        elif token.startswith("\\"):
            name = token[1:]
            if name in SYMBOLS:
                yield SYMBOLS[name], "", False
            elif name in ("text", "mathcal", "mathbf", "mathbb", "hat",
                          "widehat", "bar", "tilde", "widetilde", "sqrt", "frac"):
                argument = group()
                if name == "frac":
                    denominator = group()
                    yield "(", "", False
                    yield from argument
                    yield ")/(", "", False
                    yield from denominator
                    yield ")", "", False
                elif name == "sqrt":
                    yield "√(", "", False
                    yield from argument
                    yield ")", "", False
                elif name in ("mathbb", "mathbf", "mathcal"):
                    style = "i" if name == "mathcal" else "b"
                    yield from ((s, p, style) for s, p, _ in argument)
                elif name in ("hat", "widehat", "bar", "tilde", "widetilde"):
                    accent = {"hat": "̂", "widehat": "̂", "bar": "̄", "tilde": "̃", "widetilde": "̃"}[name]
                    first, *rest = argument
                    yield first[0] + accent, first[1], first[2]
                    yield from rest
                else:
                    yield from ((s.replace("−", "-"), p, style) for s, p, style in argument)
            elif name in ("max", "min", "inf", "lim", "%", "{", "}"):
                yield name, "", False
            elif name in (",", ";", " "):
                yield " ", "", False
            elif name != "big":
                raise ValueError(f"Unrecognized math command {token}")
        else:
            yield {"-": "−"}.get(token, token), "", False

    def sequence(stop=None):
        for token in tokens:
            if token == stop:
                return
            yield from atom(token)
        if stop:
            raise ValueError(f"Unclosed math group in {source!r}")

    return sequence()


def add_inline(paragraph, text, *, bold=False, italic=False, display=False):
    from itertools import groupby

    def run(value, position="", style=False):
        formatted = paragraph.add_run(value)
        formatted.bold = True if bold or style == "b" else None
        formatted.italic = True if italic or style == "i" else None
        if position == "_":
            formatted.font.subscript = True
        if position == "^":
            formatted.font.superscript = True

    for kind, value in ([("math", text)] if display else markdown_tokens(text)):
        if kind in ("bold", "italic"):
            add_inline(paragraph, value, bold=bold or kind == "bold",
                       italic=italic or kind == "italic")
        elif kind == "math":
            for (position, strong), group in groupby(math_runs(value), key=lambda part: part[1:]):
                run("".join(piece[0] for piece in group), position, strong)
        elif kind == "code":
            value = value.replace(">=", "≥").replace("<=", "≤")
            for index, part in enumerate(re.split(r"\bR_([WFN]\d|nt)\b", value)):
                if index % 2:
                    run("R")
                    run(part, "_")
                elif part:
                    run(part)
        else:
            run(value)


def blocks(markdown):
    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line == "---":
            continue
        if line.startswith("|"):
            rows = [line]
            while index < len(lines) and lines[index].startswith("|"):
                rows.append(lines[index])
                index += 1
            yield "table", [[cell.strip() for cell in row.strip("|").split("|")]
                            for row in rows[:1] + rows[2:]]
        elif line.startswith("$$") and line.endswith("$$"):
            yield "equation", line[2:-2]
        elif heading := re.fullmatch(r"(#{1,3}) (.*)", line):
            yield len(heading[1]), heading[2]
        elif caption := re.fullmatch(r"\*\*Figure ([1-4])\. (.+)\*\*", line):
            yield "figure", (int(caption[1]), line + " " + lines[index].strip())
            index += 1
        else:
            yield "body", line


def xml(parent, tag, **attributes):
    node = OxmlElement(f"w:{tag}")
    for name, value in attributes.items():
        node.set(qn(f"w:{name}"), str(value))
    parent.append(node)
    return node


def word_template(short_title):
    doc = Document()
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    section.header_distance = section.footer_distance = Mm(12.7)
    section.different_first_page_header_footer = True
    xml(doc.settings.element, "doNotAutoCompressPictures")
    for name in ("Plate Caption", "Journal Cell", "Display Equation"):
        doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    sizes = {"Title": 17, "Heading 1": 13, "Heading 2": 11,
             "Plate Caption": 10.5, "Journal Cell": 8.5,
             "Header": 9, "Footer": 9}
    for name in ("Normal", *sizes, "Display Equation"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(sizes.get(name, 11))
        style.font.color.rgb = RGBColor.from_string("1E242B")
        fonts = style.element.get_or_add_rPr().rFonts
        for attribute in list(fonts.attrib):
            if "theme" in attribute.lower():
                del fonts.attrib[attribute]
        for script in ("ascii", "hAnsi", "eastAsia", "cs"):
            fonts.set(qn(f"w:{script}"), "Times New Roman")
        fmt = style.paragraph_format
        fmt.line_spacing = 1.15
        fmt.space_before = Pt(0)
        fmt.space_after = Pt(5)
        fmt.widow_control = True
        if name in ("Title", "Heading 1", "Heading 2"):
            style.font.bold = True
            style.font.italic = False
            fmt.keep_with_next = fmt.keep_together = True
            fmt.space_before = Pt(8 if name != "Title" else 0)
        if name == "Journal Cell":
            fmt.space_after = Pt(0)
            fmt.line_spacing = 1.05
        if name == "Plate Caption":
            fmt.keep_together = True
            fmt.space_after = Pt(0)
    section.header.paragraphs[0].text = short_title
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    xml(footer._p, "fldSimple", instr="PAGE")
    return doc


def word_table(doc, rows):
    count = len(rows[0])
    proportions = {5: (22, 20, 20, 19, 19), 7: (14, 12, 13, 15, 15, 19, 12)}.get(count, (1,) * count)
    if rows[0][0].startswith("Base Learner"):
        proportions = (15, 9, 13, 15, 15, 15, 18)
    table = doc.add_table(rows=len(rows), cols=count)
    table.autofit = False
    props = table._tbl.tblPr
    width = props.find(qn("w:tblW"))
    width.set(qn("w:type"), "dxa")
    width.set(qn("w:w"), str(WIDTH.twips))
    borders = xml(props, "tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        style = "single" if edge in ("top", "bottom") else "nil"
        xml(borders, edge, val=style, color="1E242B", sz=8)
    margins = xml(props, "tblCellMar")
    for edge in ("top", "left", "bottom", "right"):
        xml(margins, edge, w=42 if edge in ("top", "bottom") else 60, type="dxa")
    widths = [round(WIDTH.twips * weight / sum(proportions)) for weight in proportions]
    widths[-1] += WIDTH.twips - sum(widths)
    for column, twips in zip(table.columns, widths):
        column.width = Pt(twips / 20)
    for index, (row, values) in enumerate(zip(table.rows, rows)):
        if len(values) != count:
            raise ValueError(f"Table row has {len(values)} cells, expected {count}")
        trpr = row._tr.get_or_add_trPr()
        xml(trpr, "cantSplit")
        if index == 0:
            xml(trpr, "tblHeader")
        for cell, value, twips in zip(row.cells, values, widths):
            cell.width = Pt(twips / 20)
            p = cell.paragraphs[0]
            p.style = "Journal Cell"
            if index == 0:
                tcpr = cell._tc.get_or_add_tcPr()
                xml(xml(tcpr, "tcBorders"), "bottom", val="single", color="1E242B", sz=5)
                xml(tcpr, "shd", fill="F5F6F8")
            add_inline(p, value, bold=index == 0)


def figures(variants):
    selected = {}
    for number, letter in enumerate(variants, 1):
        pngs = list((ROOT / "figure_candidates").glob(f"Fig{number}_*_Variant_{letter}.png"))
        if len(pngs) != 1 or not pngs[0].with_suffix(".pdf").is_file():
            raise ValueError(f"Expected one PNG/PDF pair for figure {number}, variant {letter}")
        selected[number] = pngs[0]
    return selected


def render_word(items, selected, path):
    doc = word_template("Settlement rules and ecosystem monitoring" if selected
                        else "Supplementary Information")
    for kind, value in items:
        if kind == "table":
            word_table(doc, value)
        elif kind == "figure":
            number, caption = value
            plate = doc.add_paragraph()
            plate.alignment = WD_ALIGN_PARAGRAPH.CENTER
            plate.paragraph_format.page_break_before = True
            plate.paragraph_format.keep_with_next = True
            plate.paragraph_format.space_after = Pt(4)
            plate.paragraph_format.line_spacing = 1
            shape = plate.add_run().add_picture(str(selected[number]), width=WIDTH)
            shape._inline.docPr.set("descr", f"Figure {number}")
            if shape.height.mm >= 200:
                raise ValueError(f"Figure {number} is too tall for its dedicated page")
            add_inline(doc.add_paragraph(style="Plate Caption"), caption)
        elif kind == "equation":
            paragraph = doc.add_paragraph(style="Display Equation")
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(paragraph, value, display=True)
        elif value != "Figure Captions":
            style = {1: "Title", 2: "Heading 1", 3: "Heading 2"}.get(kind, "Normal")
            paragraph = doc.add_paragraph(style=style)
            if value in ("Data and Code Availability",) or (isinstance(value, str) and value.startswith("Table 3.")):
                paragraph.paragraph_format.page_break_before = True
            if kind == "body" and re.match(r"^(?:\d+\.|-) ", value):
                paragraph.paragraph_format.left_indent = Pt(12)
                paragraph.paragraph_format.first_line_indent = Pt(-12)
                value = re.sub(r"^- ", "• ", value)
            add_inline(paragraph, value)
    doc.save(path)
    with ZipFile(path) as archive:
        namespace = {"w": qn("w:t").split("}")[0][1:]}
        for entry in ("word/document.xml", "word/header1.xml", "word/footer1.xml"):
            source = etree.fromstring(archive.read(entry))
            visible = "\n".join("".join(p.xpath(".//w:t/text()", namespaces=namespace))
                                for p in source.iter(qn("w:p")))
            require_clean(visible, path.name, rendered=True)


TEX_CHARS = {
    "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}", "<": r"\(<\)", ">": r"\(>\)",
    "→": r"\(\rightarrow\)", "−": r"\(-\)", "±": r"\(\pm\)", "×": r"\(\times\)",
    "≤": r"\(\le\)", "≥": r"\(\ge\)", "∞": r"\(\infty\)", "Δ": r"\(\Delta\)",
    "⁻": r"\textsuperscript{-}", "¹": r"\textsuperscript{1}", "²": r"\textsuperscript{2}",
    "³": r"\textsuperscript{3}", "⁴": r"\textsuperscript{4}", "₂": r"\textsubscript{2}",
}


def tex_escape(text):
    return "".join(TEX_CHARS.get(char, char) for char in text)


def tex_inline(text):
    output = []
    for kind, value in markdown_tokens(text):
        if kind == "math":
            output.append(r"\(" + value + r"\)")
        elif kind in ("bold", "italic"):
            macro = r"\textbf" if kind == "bold" else r"\textit"
            output.append(macro + "{" + tex_inline(value) + "}")
        else:
            output.append(tex_escape(value))
    return "".join(output)


def bibliography(lines):
    records = []
    for line in lines:
        number, entry = re.fullmatch(r"(\d+)\. (.*)", line).groups()
        match = re.fullmatch(
            r"(.+?)\. (.*?) \*([^*]+)\* (?:\*\*(\d+)\*\*, ([^ ]+) )?"
            r"\((\d{4})[ab]?\)\. https://doi\.org/(\S+)", entry,
        )
        if match:
            authors, title, journal, volume, pages, year, doi = match.groups()
            if " et al. " in entry.split(" *", 1)[0]:
                lead, title = entry.split(" et al. ", 1)
                authors, title = lead + " et al", title.split(" *", 1)[0]
            else:
                # The first full-name initial is not the end of the author list.
                head = entry.split(" *", 1)[0]
                authors, title = re.fullmatch(r"(.*(?:[A-Z]\.)) (.+)", head).groups()
            kind = "article"
            fields = dict(title=title, journal=journal, volume=volume, pages=pages, year=year, doi=doi)
        else:
            authors, title, publisher, year = re.fullmatch(
                r"(.+?)\. \*([^*]+)\* \((.+), (\d{4})\)\.", entry).groups()
            kind = "book" if number == "13" else "techreport"
            fields = dict(title=title, year=year)
            fields["publisher" if kind == "book" else "institution"] = publisher
        others = authors.endswith(" et al")
        authors = authors.removesuffix(" et al")
        if number == "13":
            authors += "."
        if number == "16":
            names = ["{Verra}"]
        else:
            person = r"([^,]+), ([A-Z]\.(?: [A-Z]\.)*)"
            names = []
            for family, initials in re.findall(person, authors.replace(" & ", ", ")):
                family = family.strip(", ")
                family = "{" + family + "}" if family.endswith(".") else family
                names.append(f"{family}, {initials}")
            if ", ".join(names).replace("{", "").replace("}", "") != authors.replace(" & ", ", "):
                raise ValueError(f"Invalid author list in reference {number}")
        if others:
            names.append("others")
        fields = {"author": " and ".join(names), **fields}
        values = [f"  {key} = {{{tex_escape(value).replace('–', '--') if key != 'author' else value}}},"
                  for key, value in fields.items() if value]
        records.append(f"@{kind}{{ref{number},\n" + "\n".join(values) + "\n}")
    return "\n\n".join(records) + "\n"


CITATIONS = dict(zip((
    "Alfonso & Price, 2012", "Anderegg et al., 2025", "Badgley et al., 2022a",
    "Badgley et al., 2022b", "Blackwell, 1953", "Canessa et al., 2015",
    "Derissen & Quaas, 2013", "Konrad & Anderson, 2023", "Lang et al., 2023",
    "Li et al., 2012", "Luhede et al., 2024", "Montiel Olea & Plagborg-Møller, 2019",
    "Raiffa & Schlaifer, 1961", "Romano & Wolf, 2005", "Steyaert et al., 2022",
    "Verra, 2025", "West et al., 2023", "Wu et al., 2026", "Wunder et al., 2018",
), (f"ref{number}" for number in range(1, 20))))
CITATIONS["Badgley et al., 2022a,b"] = "ref3,ref4"


def tex_citations(text):
    label = "|".join(map(re.escape, sorted(CITATIONS, key=len, reverse=True)))
    citations = re.compile(
        rf"\((?P<group>(?:{label})(?:; (?:{label}))*)\)"
        rf"|(?P<narrative>Raiffa and Schlaifer \(1961\))"
        rf"|(?P<embedded>{label})"
    )
    output = []
    cursor = 0
    for match in citations.finditer(text):
        output.append(tex_inline(text[cursor:match.start()]))
        if match["group"]:
            keys = ",".join(CITATIONS[name] for name in match["group"].split("; "))
            output.append(r"\citep{" + keys + "}")
        elif match["narrative"]:
            output.append(r"\citet{ref13}")
        else:
            # These citations share parentheses with explanatory text.
            output.append(r"\citealp{" + CITATIONS[match["embedded"]] + "}")
        cursor = match.end()
    output.append(tex_inline(text[cursor:]))
    return "".join(output)


def verify_citations(tex, bib):
    keys = re.findall(r"^@\w+\{([^,]+),", bib, re.M)
    cited = {key.strip() for group in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex)
             for key in group.split(",")}
    if len(keys) != 19 or len(set(keys)) != 19 or cited != set(keys) or r"\nocite" in tex:
        raise ValueError("Main manuscript citations do not match all 19 bibliography entries")


def render_tex(items, selected, path, bib=None):
    output = [r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=25.4mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,mathptmx}
\usepackage{graphicx,booktabs,array,tabularx}
\usepackage[authoryear,round]{natbib}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\linespread{1.15}
\begin{document}"""]
    for kind, value in items:
        if value == "References":
            output += [r"\bibliographystyle{plainnat}", r"\bibliography{references}"]
            break
        if kind == 1:
            output += [r"\begin{center}\LARGE\bfseries " + tex_inline(value) + r"\end{center}"]
        elif kind in (2, 3):
            command = r"\section*" if kind == 2 else r"\subsection*"
            output.append(command + "{" + tex_inline(value) + "}")
        elif kind == "table":
            spec = r"@{}" + (r">{\raggedright\arraybackslash}X" * len(value[0])) + r"@{}"
            output += [r"\par\begingroup\small", r"\setlength{\tabcolsep}{3pt}",
                       r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule"]
            for index, row in enumerate(value):
                output.append(" & ".join(tex_inline(cell) for cell in row) + r" \\")
                if index == 0:
                    output.append(r"\midrule")
            output += [r"\bottomrule", r"\end{tabularx}", r"\par\endgroup"]
        elif kind == "figure":
            number, caption = value
            output += [r"\clearpage", r"\noindent\begin{minipage}{\linewidth}",
                       r"\includegraphics[width=159.2mm]{../figure_candidates/"
                       + selected[number].with_suffix(".pdf").name + "}",
                       r"\par\small " + tex_inline(caption), r"\end{minipage}"]
        elif kind == "equation":
            output.append(r"\[" + value + r"\]")
        else:
            output.append(tex_citations(value) if bib is not None else tex_inline(value))
        output.append("")
    output.append(r"\end{document}")
    result = "\n".join(output) + "\n"
    require_clean(result, path.name)
    if bib is not None:
        verify_citations(result, bib)
    if CODE in result:
        raise ValueError(f"Unconverted Markdown code in {path.name}")
    path.write_text(result, encoding="utf-8")


PAGE = (210 * mm, 297 * mm)
MARGIN = 25.4 * mm
BODY_WIDTH = 159.2 * mm
BODY_HEIGHT = PAGE[1] - 2 * MARGIN
INK = colors.HexColor("#1E242B")
FOLIO = colors.HexColor("#4B5563")
FACES = ("TNR", "TNR-Bold", "TNR-Italic", "TNR-BoldItalic")


@lru_cache(maxsize=1)
def register_pdf_fonts():
    windows = Path(os.environ.get("WINDIR", "/Windows")) / "Fonts"
    candidates = [
        (windows, ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")),
        (Path("/Library/Fonts"), tuple(f"Times New Roman{x}.ttf" for x in ("", " Bold", " Italic", " Bold Italic"))),
        (Path("/usr/share/fonts/truetype/msttcorefonts"), ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")),
        (Path("/usr/share/fonts/truetype/liberation2"), tuple(f"LiberationSerif-{x}.ttf" for x in ("Regular", "Bold", "Italic", "BoldItalic"))),
        (Path("/usr/share/fonts/truetype/dejavu"), tuple(f"DejaVuSerif{x}.ttf" for x in ("", "-Bold", "-Italic", "-BoldItalic"))),
    ]
    for directory, names in candidates:
        if all((directory / name).is_file() for name in names):
            for face, name in zip(FACES, names):
                pdfmetrics.registerFont(TTFont(face, str(directory / name)))
            break
    else:
        raise FileNotFoundError("Install Times New Roman or a supported TrueType serif family.")
    pdfmetrics.registerFontFamily("TNR", *FACES)
    math_fonts = [windows / "seguisym.ttf",
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                  Path("/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf"),
                  Path("/Library/Fonts/Arial Unicode.ttf")]
    coverage = {}
    for path in math_fonts:
        if path.is_file():
            name = "TNRMath" if not coverage else f"TNRMath{len(coverage) + 1}"
            pdfmetrics.registerFont(TTFont(name, str(path)))
            coverage[name] = pdfmetrics.getFont(name).face.charToGlyph
    return coverage


def pdf_inline(text, *, display=False, bold=False, italic=False):
    from itertools import groupby

    def emit(value, position="", style=False):
        face = FACES[(2 if italic or style == "i" else 0) + (1 if bold or style == "b" else 0)]
        cmap = pdfmetrics.getFont(face).face.charToGlyph
        fallback = register_pdf_fonts()

        def font(char):
            if char not in "∈⊆∪" and cmap.get(ord(char)):
                return face
            for name, coverage in fallback.items():
                if coverage.get(ord(char)):
                    return name
            raise ValueError(f"No glyph for {char!r} (U+{ord(char):04X})")

        result = "".join(f'<font name="{name}">{escape("".join(chars))}</font>'
                         for name, chars in groupby(value, font))
        if position:
            tag = "sub" if position == "_" else "super"
            result = f'<{tag} rise="3">{result}</{tag}>'
        return result

    result = []
    for kind, value in ([("math", text)] if display else markdown_tokens(text)):
        if kind in ("bold", "italic"):
            result.append(pdf_inline(value, bold=bold or kind == "bold",
                                     italic=italic or kind == "italic"))
        elif kind == "math":
            for (position, strong), runs in groupby(math_runs(value), key=lambda run: run[1:]):
                result.append(emit("".join(run[0] for run in runs), position, strong))
        elif kind == "code":
            value = value.replace(">=", "≥").replace("<=", "≤")
            for index, part in enumerate(re.split(r"\bR_([WFN]\d|nt)\b", value)):
                result.append(emit("R") + emit(part, "_") if index % 2 else emit(part))
        else:
            result.append(emit(value))
    return "".join(result)


def pdf_table(rows, style):
    count = len(rows[0])
    proportions = {
        5: (21, 18, 20, 20, 21),
        7: (14, 12, 13, 15, 15, 19, 12),
    }.get(count, (1,) * count)
    if rows[0][0].startswith("Base Learner"):
        proportions = (15, 10, 13, 15, 15, 15, 17)
    cells = [[Paragraph(pdf_inline(value, bold=not index), style) for value in row]
             for index, row in enumerate(rows)]
    return Table(cells, colWidths=[BODY_WIDTH * w / sum(proportions) for w in proportions],
                 repeatRows=1, splitByRow=1, style=TableStyle([
                     ("FONTNAME", (0, 0), (-1, -1), "TNR"),
                     ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F5F6F8")),
                     ("LINEABOVE", (0, 0), (-1, 0), 1, INK),
                     ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
                     ("LINEBELOW", (0, -1), (-1, -1), 1, INK),
                     ("VALIGN", (0, 0), (-1, -1), "TOP"),
                     ("TOPPADDING", (0, 0), (-1, -1), 3),
                     ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                     ("LEFTPADDING", (0, 0), (-1, -1), 3),
                     ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                 ]))


class PlateSpace(Spacer):
    def __init__(self, height, source, placements):
        super().__init__(BODY_WIDTH, height)
        self.source = source
        self.placements = placements

    def drawOn(self, canvas, x, y, _sW=0):
        self.placements.append((canvas.getPageNumber() - 1, self.source,
                                pymupdf.Rect(x, PAGE[1] - y - self.height,
                                              x + self.width, PAGE[1] - y)))


def render_pdf(items, selected, path):
    register_pdf_fonts()
    body = ParagraphStyle("Body", fontName="TNR", textColor=INK, fontSize=10.5,
                          leading=14.2, spaceAfter=5, splitLongWords=0,
                          allowWidows=0, allowOrphans=0)
    styles = {
        1: ParagraphStyle("Title", parent=body, fontSize=16, leading=20,
                          alignment=TA_CENTER, spaceAfter=12, keepWithNext=True),
        2: ParagraphStyle("Heading 1", parent=body, fontSize=12.5, leading=16,
                          spaceBefore=8, keepWithNext=True),
        3: ParagraphStyle("Heading 2", parent=body, spaceBefore=6, keepWithNext=True),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=8, leading=13.5, splitLongWords=1, spaceAfter=0),
        "caption": ParagraphStyle("Plate Caption", parent=body, fontSize=9.5, leading=12.5,
                                  spaceBefore=5, spaceAfter=0),
        "math_body": ParagraphStyle("Math Body", parent=body, leading=16.5),
        "equation": ParagraphStyle("Display Equation", parent=body, alignment=TA_CENTER, leading=16.5,
                                   spaceBefore=4, spaceAfter=6),
        "ref": ParagraphStyle("Reference", parent=body, fontSize=9.5, leading=12.5,
                              leftIndent=14, firstLineIndent=-14),
    }
    short = "Settlement rules and ecosystem monitoring" if selected else "Supplementary Information"

    def folio(canvas, doc):
        canvas.setFillColor(FOLIO)
        canvas.setFont("TNR-Italic", 9)
        canvas.drawString(MARGIN, PAGE[1] - MARGIN / 2, short)
        canvas.setFont("TNR", 9)
        canvas.drawRightString(PAGE[0] - MARGIN, MARGIN / 2, str(doc.page))

    story = []
    placements = []
    refs = False
    plate = False
    for kind, value in items:
        if value == "Figure Captions":
            continue
        if kind == "figure":
            number, caption = value
            source = selected[number].with_suffix(".pdf")
            with pymupdf.open(source) as figure:
                rect = figure[0].rect
                if len(figure) != 1 or abs(rect.width - BODY_WIDTH) > 0.001:
                    raise ValueError(f"{source.name}: expected a single full-width plate")
                height = BODY_WIDTH * rect.height / rect.width
            label = Paragraph(pdf_inline(caption), styles["caption"])
            if height + label.wrap(BODY_WIDTH, BODY_HEIGHT)[1] + 5 > BODY_HEIGHT:
                raise ValueError(f"{source.name}: plate and caption exceed the frame")
            story.extend([PageBreak(), PlateSpace(height, source, placements), label])
            plate = True
            continue
        if plate:
            story.append(PageBreak())
            plate = False
        if kind == "table":
            story.append(pdf_table(value, styles["cell"]))
        else:
            style = styles["ref"] if refs else styles.get(kind, body)
            value = re.sub(r"^- ", "• ", value) if kind == "body" else value
            markup = pdf_inline(value, display=kind == "equation", bold=kind in (1, 2, 3))
            if style is body and re.search(r"<(?:sub|super)\b", markup):
                style = styles["math_body"]
            story.append(Paragraph(markup, style))
            refs = refs or value == "References"
    stream = BytesIO()
    doc = BaseDocTemplate(stream, pagesize=PAGE, title=short, author="",
                          leftMargin=MARGIN, rightMargin=MARGIN,
                          topMargin=MARGIN, bottomMargin=MARGIN)
    frame = Frame(MARGIN, MARGIN, BODY_WIDTH, BODY_HEIGHT, leftPadding=0,
                  rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([
        PageTemplate("First", [frame], autoNextPageTemplate="Later"),
        PageTemplate("Later", [frame], onPage=folio),
    ])
    doc.build(story, canvasmaker=lambda *a, **kw: Canvas(
        *a, **{**kw, "invariant": 1, "initialFontName": "TNR", "pageCompression": 1}))
    with pymupdf.open(stream=stream.getvalue(), filetype="pdf") as pdf:
        for index, source, rect in placements:
            if abs(rect.y0 - MARGIN) > 0.001:
                raise ValueError(f"{source.name}: plate did not start at the top margin")
            with pymupdf.open(source) as figure:
                pdf[index].show_pdf_page(rect, figure, 0)
        path.write_bytes(pdf.tobytes(garbage=4, deflate=True, no_new_id=True))
    return [index + 1 for index, _, _ in placements]


def glyph_collisions(page):
    """Find positive-area intersections between glyphs on distinct extracted lines."""
    lines = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            chars = [(char["c"], pymupdf.Rect(char["bbox"]))
                     for span in line["spans"] for char in span["chars"]
                     if char["c"].strip()]
            if chars:
                lines.append((pymupdf.Rect(line["bbox"]), chars))
    lines.sort(key=lambda item: item[0].y0)
    collisions = []
    for i, (bounds, chars) in enumerate(lines):
        for other_bounds, other_chars in lines[i + 1:]:
            if other_bounds.y0 >= bounds.y1:
                break
            if bounds.intersects(other_bounds):
                for first, a in chars:
                    for second, b in other_chars:
                        if a.intersects(b):
                            area = a & b
                            if area.width > 0.01 and area.height > 0.01:
                                collisions.append((first, second, tuple(area)))
    return collisions


def verify_pdf(path, plates=(), preview=False):
    with pymupdf.open(path) as pdf:
        font_xrefs = set()
        tables = []
        for page in pdf:
            number = page.number + 1
            if any(abs(actual - expected) > 0.001
                   for actual, expected in zip((page.rect.width, page.rect.height), PAGE)):
                raise ValueError(f"{path.name}: page {number} is not A4")
            collisions = glyph_collisions(page)
            if collisions:
                raise ValueError(f"{path.name}: {len(collisions)} cross-line glyph collisions "
                                 f"on page {number}: {collisions[:6]}")
            text = page.get_text()
            require_clean(text, f"{path.name} page {number}", rendered=True)
            body = page.get_text(clip=pymupdf.Rect(MARGIN - 1, MARGIN - 1,
                                                  PAGE[0] - MARGIN + 1, PAGE[1] - MARGIN + 1))
            assert not CORRUPTED_GLYPHS.search(text), f"{path.name}: corrupted glyph on page {number}"
            assert "c_{sup-t}" not in text and "\\" not in text, f"{path.name}: raw math on page {number}"
            assert not re.search(r"\$(?!\s*\d)", text), f"{path.name}: math delimiter on page {number}"
            if not body.strip() or "\0" in text or page.get_image_info() or page.get_images():
                raise ValueError(f"{path.name}: empty body, invalid text, or raster image on page {number}")
            if number in plates and not re.search(r"Figure [1-4]\.", body):
                raise ValueError(f"{path.name}: missing plate caption on page {number}")
            font_xrefs.update(font[0] for font in page.get_fonts())
            if any(drawing["fill"] and all(abs(a - b) < 0.002 for a, b in zip(
                    drawing["fill"], colors.HexColor("#F5F6F8").rgb()))
                   for drawing in page.get_drawings()):
                tables.append(number)
            if preview:
                directory = AUDIT / "pdf_preview_pages"
                directory.mkdir(parents=True, exist_ok=True)
                page.get_pixmap(dpi=150, alpha=False).save(directory / f"{STEMS[path.stem]}_{number:02d}.png")
        fonts = [pdf.extract_font(xref) for xref in font_xrefs]
        if not fonts or any(ext != "ttf" or not data for _, ext, _, data in fonts):
            raise ValueError(f"{path.name}: all fonts must be embedded TrueType")
        return {"pages": len(pdf), "figure_pages": list(plates), "table_pages": tables,
                "embedded_fonts": sorted({font[0] for font in fonts}),
                "raster_images": 0, "empty_pages": 0, "prohibited_terms": 0,
                "raw_backslashes": 0, "corrupted_glyphs": 0, "literal_math_delimiters": 0,
                "cross_line_glyph_collisions": 0, "a4": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="A,A,A,A", help="A/B/C for figures 1–4")
    parser.add_argument("--sources-only", action="store_true", help="Generate Word and TeX without PDF export")
    parser.add_argument("--previews", action="store_true", help="Render key pages at 150 DPI")
    args = parser.parse_args()
    variants = tuple(letter.strip().upper() for letter in args.variants.split(","))
    if len(variants) != 4 or any(letter not in ("A", "B", "C") for letter in variants):
        parser.error("--variants requires four comma-separated choices from A, B, C")
    selected = figures(variants)
    for stem, short in STEMS.items():
        items = list(blocks((MS / f"{stem}.md").read_text(encoding="utf-8-sig")))
        bib = None
        if short == "main":
            ref_index = items.index((2, "References"))
            bib = bibliography([value for _, value in items[ref_index+1:]])
            require_clean(bib, "references.bib")
            (MS / "references.bib").write_text(bib, encoding="utf-8")
        render_word(items, selected if short == "main" else {}, MS / f"{stem}.docx")
        render_tex(items, selected, MS / f"{stem}.tex", bib)
        if not args.sources_only:
            path = MS / f"{stem}.pdf"
            plates = render_pdf(items, selected if short == "main" else {}, path)
            if len(plates) != (4 if short == "main" else 0):
                raise ValueError(f"{stem}: incorrect number of figure plates")
            print(stem, json.dumps(verify_pdf(path, plates, preview=args.previews)))


if __name__ == "__main__":
    main()
