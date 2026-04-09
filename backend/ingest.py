# backend/ingest.py

import os
import json
import zipfile
import xml.etree.ElementTree as ET

import pytesseract
from pytesseract import TesseractNotFoundError
from PIL import Image, ImageEnhance
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

ACTIVE_CHUNKS_FILE = "active_chunks.json"


tesseract_path = os.getenv("TESSERACT_CMD")
if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path


def load_document(file_path: str):
    ext = file_path.split(".")[-1].lower()

    if ext == "txt":
        return TextLoader(file_path).load()

    if ext == "pdf":
        return PyPDFLoader(file_path).load()

    if ext == "docx":
        try:
            from langchain_community.document_loaders import Docx2txtLoader
            return Docx2txtLoader(file_path).load()
        except ModuleNotFoundError:
            try:
                from docx import Document as PyDocxDocument
                doc = PyDocxDocument(file_path)
                text = "\n".join([p.text for p in doc.paragraphs]).strip()
                if not text:
                    raise ValueError("No readable text found in DOCX file.")
                return [Document(page_content=text, metadata={"source": file_path})]
            except ModuleNotFoundError:
                # Dependency-free fallback: parse DOCX XML directly.
                try:
                    with zipfile.ZipFile(file_path, "r") as docx_zip:
                        xml_content = docx_zip.read("word/document.xml")
                    root = ET.fromstring(xml_content)
                    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                    text_nodes = [node.text for node in root.findall(".//w:t", ns) if node.text]
                    text = " ".join(text_nodes).strip()
                except Exception as e:
                    raise ValueError(
                        "Failed to read DOCX content. The file may be corrupted or unsupported."
                    ) from e

                if not text:
                    raise ValueError("No readable text found in DOCX file.")
                return [Document(page_content=text, metadata={"source": file_path})]

    if ext in ["xlsx", "xls"]:
        return UnstructuredExcelLoader(file_path).load()

    if ext in ["png", "jpg", "jpeg"]:
        img = Image.open(file_path)
        img = ImageEnhance.Contrast(img).enhance(2)
        try:
            text = pytesseract.image_to_string(img)
        except TesseractNotFoundError as e:
            raise ValueError(
                "Tesseract OCR is not installed. Install Tesseract and set TESSERACT_CMD in backend/.env."
            ) from e

        if not text.strip():
            raise ValueError("No text found in image")

        return [Document(page_content=text, metadata={"source": file_path})]

    raise ValueError(f"Unsupported file type: {ext}")


def ingest(file_path: str) -> str:
    documents = load_document(file_path)
    if not documents:
        raise ValueError("No content extracted")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = splitter.split_documents(documents)
    if not docs:
        raise ValueError("No chunks created")

    try:
        chunks = [d.page_content for d in docs if d.page_content and d.page_content.strip()]
        payload = {
            "source": file_path,
            "chunks": chunks,
        }
        with open(ACTIVE_CHUNKS_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception as e:
        raise ValueError(f"Failed to write local chunk index: {e}") from e

    return "File processed successfully"
