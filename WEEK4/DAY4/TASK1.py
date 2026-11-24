"""Generate and inspect eight dummy resumes (PDF/text) with PyMuPDF.

Run with no arguments to create sample_resumes/ and analyze its files. Scanned
PDFs are detected as having no extractable text; OCR is intentionally not run.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    raise SystemExit("PyMuPDF is required. Install it with: python -m pip install PyMuPDF")

SUPPORTED = {".pdf", ".txt"}
PAGE_LINE = re.compile(r"^\s*(?:(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]\s*\d+\s*[-–—])\s*$", re.I)
GENERIC_HEADER = re.compile(r"^\s*(?:resume|curriculum vitae|confidential)\s*$", re.I)
TOKEN_RE = re.compile(r"[\w]+(?:[.+#/'’-][\w]+)*", re.UNICODE)

DUMMY_RESUMES = [
    ("resume_01.pdf", "Maya Chen", "Software engineer with 5 years of experience. Skills: Python, Django, PostgreSQL, Docker. Education: BSc Computer Science."),
    ("resume_02.pdf", "Noah Patel", "Data analyst with 3 years of experience. Skills: SQL, Excel, Power BI, Python. Built reporting dashboards for retail teams."),
    ("resume_03.pdf", "Leila Morgan", "UX designer with 6 years of experience. Skills: Figma, prototyping, usability testing, accessibility. Led mobile redesign projects."),
    ("resume_04.pdf", "Omar Rivera", "Cloud engineer with 4 years of experience. Skills: AWS, Terraform, Kubernetes, CI/CD. Supported production infrastructure."),
    ("resume_05.txt", "Ava Kim", "Cybersecurity analyst with 2 years of experience. Skills: Linux, Wireshark, Splunk, incident response."),
    ("resume_06.txt", "Eli Thompson", "Project coordinator with 7 years of experience. Skills: Agile, Jira, budgeting, stakeholder communication."),
    ("resume_07.txt", "Sara Okafor", "Frontend developer with 1 year of experience. Skills: JavaScript, React, CSS, accessibility."),
    ("scanned.pdf", "Ravi Shah", "Network technician with 8 years of experience. Skills: Cisco, routing, switching, network monitoring."),
]


def clean_text(text):
    """Normalize whitespace and remove standalone page numbers and generic headers."""
    cleaned = []
    for line in text.replace("\u00a0", " ").splitlines():
        line = re.sub(r"[\t ]+", " ", line).strip()
        if not line or PAGE_LINE.fullmatch(line) or GENERIC_HEADER.fullmatch(line):
            continue
        cleaned.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned)).strip()


def _repeated_page_matter(page_texts):
    """Identify identical lines repeated at the top or bottom of multiple PDF pages."""
    locations = Counter()
    for text in page_texts:
        lines = [re.sub(r"\s+", " ", x).strip() for x in text.splitlines() if x.strip()]
        for line in set(lines[:2] + lines[-2:]):
            if not PAGE_LINE.fullmatch(line):
                locations[line] += 1
    return {line for line, count in locations.items() if count >= 2}


def read_resume(path):
    """Extract and clean resume text from a PDF or UTF-8 text file.

    Raises ValueError with a user-readable message for empty, scanned, or
    unsupported files. The returned string is ready for counting or analysis.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raw = path.read_text(encoding="latin-1")
        text = clean_text(raw)
        if not text:
            raise ValueError("no text found (empty text file)")
        return text
    if suffix != ".pdf":
        raise ValueError(f"unsupported file type: {suffix or '(no extension)'}")
    try:
        with fitz.open(path) as document:
            page_texts = [page.get_text("text") for page in document]
    except Exception as exc:
        raise ValueError(f"could not read PDF ({exc})") from exc
    repeated = _repeated_page_matter(page_texts)
    retained = []
    for page_text in page_texts:
        lines = [line for line in page_text.splitlines()
                 if re.sub(r"\s+", " ", line).strip() not in repeated]
        retained.append("\n".join(lines))
    text = clean_text("\n".join(retained))
    if not text:
        raise ValueError("no text found (scanned/image-only or blank PDF; OCR is required)")
    return text


def _create_text_pdf(path, person, text, two_pages=False):
    document = fitz.open()
    if two_pages:
        page1 = document.new_page()
        page1.insert_text((50, 40), f"Resume | {person}", fontsize=9, color=(0.4, 0.4, 0.4))
        page1.insert_textbox(fitz.Rect(50, 75, 545, 700), text, fontsize=12, lineheight=1.35)
        page1.insert_text((280, 780), "Page 1 of 2", fontsize=9)
        page2 = document.new_page()
        page2.insert_text((50, 40), f"Resume | {person}", fontsize=9, color=(0.4, 0.4, 0.4))
        page2.insert_textbox(fitz.Rect(50, 75, 545, 700), "Additional experience\n\n" + text, fontsize=12, lineheight=1.35)
        page2.insert_text((280, 780), "Page 2 of 2", fontsize=9)
    else:
        page = document.new_page()
        page.insert_text((50, 45), f"Resume | {person}", fontsize=9, color=(0.4, 0.4, 0.4))
        page.insert_textbox(fitz.Rect(50, 80, 545, 740), text, fontsize=12, lineheight=1.4)
        page.insert_text((280, 780), "Page 1", fontsize=9)
    document.save(path)
    document.close()


def create_sample_resumes(folder):
    """Create four text PDFs, three TXT files, and one image-only scanned PDF."""
    folder.mkdir(parents=True, exist_ok=True)
    for index, (filename, person, paragraph) in enumerate(DUMMY_RESUMES):
        path = folder / filename
        if path.exists():
            continue
        if filename.endswith(".txt"):
            path.write_text(f"{person}\n\n{paragraph}\n", encoding="utf-8")
        elif filename == "scanned.pdf":
            # Render dummy resume text to pixels, then embed only the image in a PDF.
            source = fitz.open()
            page = source.new_page(width=595, height=842)
            page.insert_text((50, 55), person, fontsize=18)
            page.insert_textbox(fitz.Rect(50, 100, 545, 740), paragraph, fontsize=13, lineheight=1.5)
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image_pdf = fitz.open()
            image_page = image_pdf.new_page(width=595, height=842)
            image_page.insert_image(image_page.rect, pixmap=pix)
            image_pdf.save(path)
            image_pdf.close()
            source.close()
        else:
            _create_text_pdf(path, person, paragraph, two_pages=(index == 1))


def analyze_folder(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"No PDF or TXT resumes found in {folder}")
        return 1
    print(f"Found {len(files)} resume file(s) in {folder}")
    for path in files:
        try:
            text = read_resume(path)
            characters = len(text)
            tokens = len(TOKEN_RE.findall(text))
            print(f"{path.name}: {characters} characters, {tokens} word-like tokens")
        except ValueError as exc:
            print(f"{path.name}: Error - {exc}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", help="Analyze an existing folder of .pdf and .txt resumes")
    parser.add_argument("--samples-dir", default=str(Path(__file__).resolve().parent / "sample_resumes"),
                        help="Folder for the eight generated dummy resumes (default: ./sample_resumes)")
    args = parser.parse_args()
    if args.input_dir:
        folder = Path(args.input_dir)
    else:
        folder = Path(args.samples_dir)
        create_sample_resumes(folder)
    return analyze_folder(folder)

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Interrupted")
