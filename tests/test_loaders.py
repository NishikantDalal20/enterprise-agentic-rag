import os
import sys
sys.path.insert(0, os.path.abspath("."))

from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.office import parse_office
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text


def test_docx_loader():
    path = "DATA/true_data/cronjobs.docx"
    assert os.path.exists(path)
    text = parse_office(path)
    assert len(text) > 1000
    assert "cronjob" in text.lower()


def test_pptx_loader():
    path = "DATA/true_data/architecture.pptx"
    assert os.path.exists(path)
    text = parse_office(path)
    assert len(text) > 500
    assert "slide" in text.lower()


def test_html_loader():
    path = "DATA/true_data/job_management.html"
    assert os.path.exists(path)
    text = parse_html(path)
    assert len(text) > 500
    assert "<script>" not in text
    assert "job" in text.lower()


def test_text_loader():
    path = "DATA/true_data/parallel_work_queue.txt"
    assert os.path.exists(path)
    text = parse_text(path)
    assert len(text) > 200
    assert "queue" in text.lower()


def test_pdf_loader():
    path = "DATA/noisy_data/A Quick Guide To LaTeX.pdf"
    if os.path.exists(path):
        text = parse_pdf(path)
        assert len(text) > 100
        assert "latex" in text.lower()


if __name__ == "__main__":
    test_docx_loader()
    test_pptx_loader()
    test_html_loader()
    test_text_loader()
    test_pdf_loader()
    print("All multi-format document loader tests passed successfully!")

