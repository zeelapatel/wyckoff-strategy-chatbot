"""Document loader for various file formats"""

import pandas as pd
import streamlit as st
from pathlib import Path
import PyPDF2
import pdfplumber
from docx import Document


class DocumentLoader:
    """Load documents from various file formats"""
    
    @staticmethod
    def load_pdf(file_path):
        """Load text from PDF file"""
        text = ""
        try:
            # Try pdfplumber first (better for text extraction)
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            # Fallback to PyPDF2
            try:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
            except Exception as e2:
                st.warning(f"Error reading PDF {file_path}: {e2}")
        return text
    
    @staticmethod
    def load_csv(file_path):
        """Load text from CSV file"""
        texts = []
        try:
            df = pd.read_csv(file_path)
            # Handle different CSV structures
            if 'questions' in df.columns and 'answers' in df.columns:
                # Q&A format
                for _, row in df.iterrows():
                    if pd.notna(row.get('questions')) and pd.notna(row.get('answers')):
                        texts.append(f"Q: {row['questions']}\nA: {row['answers']}")
            else:
                # General CSV - convert all columns to text
                for _, row in df.iterrows():
                    row_text = " ".join([str(val) for val in row.values if pd.notna(val)])
                    if row_text.strip():
                        texts.append(row_text)
        except Exception as e:
            st.warning(f"Error reading CSV {file_path}: {e}")
        return "\n\n".join(texts)
    
    @staticmethod
    def load_txt(file_path):
        """Load text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            st.warning(f"Error reading TXT {file_path}: {e}")
            return ""
    
    @staticmethod
    def load_docx(file_path):
        """Load text from DOCX file"""
        try:
            doc = Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text
        except Exception as e:
            st.warning(f"Error reading DOCX {file_path}: {e}")
            return ""
    
    @staticmethod
    def load_file(file_path):
        """Load file based on extension"""
        file_ext = Path(file_path).suffix.lower()
        file_name = Path(file_path).name
        
        if file_ext == '.pdf':
            text = DocumentLoader.load_pdf(file_path)
        elif file_ext == '.csv':
            text = DocumentLoader.load_csv(file_path)
        elif file_ext == '.txt':
            text = DocumentLoader.load_txt(file_path)
        elif file_ext == '.docx':
            text = DocumentLoader.load_docx(file_path)
        else:
            st.warning(f"Unsupported file type: {file_ext}")
            return None
        
        return {
            'file_name': file_name,
            'file_path': file_path,
            'text': text,
            'file_type': file_ext
        }

