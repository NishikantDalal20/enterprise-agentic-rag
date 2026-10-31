import os
import logfire
from typing import Optional


def parse_docx(file_path: str) -> str:
    """
    Extract text from a Word document using python-docx.
    Includes paragraphs and tables.
    """
    import docx
    doc = docx.Document(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    
    # Also extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
            if row_text:
                paragraphs.append(row_text)
                
    return "\n\n".join(paragraphs)


def parse_pptx(file_path: str) -> str:
    """
    Extract text from PowerPoint presentations using python-pptx.
    Extracts slide titles, body shapes, notes and tables.
    """
    from pptx import Presentation
    prs = Presentation(file_path)
    slide_texts = []
    
    for slide_num, slide in enumerate(prs.slides, 1):
        slide_parts = [f"--- Slide {slide_num} ---"]
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_parts.append(shape.text.strip())
            elif shape.has_table:
                for row in shape.table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        slide_parts.append(" | ".join(row_cells))
        if len(slide_parts) > 1:
            slide_texts.append("\n".join(slide_parts))
            
    return "\n\n".join(slide_texts)


def parse_office(file_path: str) -> str:
    """
    Parses Office documents (.docx, .pptx) using native Python libraries (python-docx, python-pptx)
    with a graceful fallback to Unstructured if available.
    Avoids Windows msys / cygwin NtCreateDirectoryObject crashes.
    """
    ext = file_path.lower().rsplit(".", 1)[-1]
    
    try:
        if ext == "docx":
            full_text = parse_docx(file_path)
        elif ext == "pptx":
            full_text = parse_pptx(file_path)
        else:
            # Fallback to unstructured for other office formats
            from unstructured.partition.auto import partition
            elements = partition(filename=file_path)
            full_text = "\n".join([str(el) for el in elements])
            
        if not full_text.strip():
            logfire.warning(f"Empty text parsed from office file {file_path}")
        return full_text
    except Exception as e:
        logfire.error(f"Office parse failed for {file_path}: {e}")
        raise
