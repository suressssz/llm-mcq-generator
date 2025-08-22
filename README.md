# Auto MCQ Generator

A Streamlit-based web application that automatically generates multiple-choice questions (MCQs) with explanations from user-provided text or uploaded documents (PDF, DOCX, TXT) using the Langchain Groq LLM API.

---

## Technologies used

- Python (Streamlit)
- File parsing (PDF, DOCX, TXT)
- Advanced AI integration (Langchain + Groq LLM)
- PDF/Text export and clean error handling

---

## Features

- Upload PDF, DOCX, or TXT documents, or directly paste text.
- Extract and preprocess file text automatically.
- Generate clear, well-structured MCQs (with explanations) using an AI model.
- Customizable MCQ count and model selection.
- Display, review, and download generated MCQs as TXT or PDF.
- Handles special characters and Unicode issues for robust PDF downloads.
- Securely stores API keys with `.env`.

---

## How It Works

1. **Input:**  
   Upload a document or paste text.

2. **Configure:**  
   Select number of MCQs and Groq model.

3. **Generate:**  
   Click "Generate MCQs" for AI-powered, explained question creation.

4. **Review & Download:**  
   View MCQs in the app and download as TXT/PDF.

