# Clinical AI Assistant - RAG-based Medical Research System

[![SJSU](https://img.shields.io/badge/SJSU-CMPE%20256-green)](https://www.sjsu.edu)
[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal)](https://fastapi.tiangolo.com/)
[![Groq](https://img.shields.io/badge/Groq-LLM-purple)](https://groq.com/)

**CMPE 256 Recommender Systems - Data Science Hackathon**  
**San José State University - Fall 2025**  
**Professor: Chandrasekar Vuppalapati**

---

## 🎯 Project Overview

The **Clinical AI Assistant** is an advanced Retrieval-Augmented Generation (RAG) system that helps clinicians access evidence-based information from clinical trials and IEEE research papers using Groq's DeepSeek LLM.

### Key Features

- ✅ **RAG Architecture**: Combines semantic search with LLM generation
- ✅ **Source-Grounded**: Only answers from provided data sources
- ✅ **Real-Time**: Responses in < 3 seconds
- ✅ **Interactive UI**: User-friendly web interface
- ✅ **RESTful API**: Programmatic access

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Groq API Key

Get free API key at [console.groq.com](https://console.groq.com)

```bash
export GROQ_API_KEY='your-api-key-here'
```

### 3. Run Application

```bash
python app.py
```

Visit: **http://localhost:8000**

---

## 📝 Sample Queries

- "What are the best predictive algorithms for heart attack detection?"
- "How does SVM compare with KNN for heart-disease classification?"
- "What role does fog computing play in real-time cardiac prediction?"
- "What IoT frameworks enhance knee-surgery outcomes?"
- "Which studies analyze Long COVID through big-data analytics?"
- "What deep-learning models could accelerate COVID-19 research in Bangladesh?"

---

## 🏗️ Architecture

```
Web Interface → FastAPI → RAG Engine → ChromaDB + Groq LLM
```

**Components:**
- **Retrieval**: Semantic search using ChromaDB vector database
- **Augmentation**: Context assembly from clinical trials + papers
- **Generation**: Groq LLM (DeepSeek R1 Distill Llama 70B)

---

## 📚 Knowledge Base

- **20 Clinical Trials** covering heart disease, diabetes, COVID-19, knee surgery
- **5 IEEE Research Papers** on ML/AI in healthcare
- **Vector Embeddings**: all-MiniLM-L6-v2 (384 dimensions)

---

## 📁 Project Structure

```
clinical_ai_assistant/
├── app.py                      # FastAPI application
├── clinical_assistant.py       # RAG engine
├── requirements.txt            # Dependencies
├── data/
│   ├── clinical_trials.csv
│   └── research_papers/
└── templates/
    └── index.html
```

---

## 🔧 Configuration

### Groq API Key (Required)

```bash
# Linux/macOS
export GROQ_API_KEY='your-key'

# Windows CMD
set GROQ_API_KEY=your-key

# Windows PowerShell
$env:GROQ_API_KEY="your-key"
```

---

## 🐛 Troubleshooting

**"GROQ_API_KEY not set"**
- Solution: Export the environment variable

**"Cannot import chromadb"**
- Solution: `pip install -r requirements.txt`

**Slow first query**
- Solution: Normal - models initialize on first use

---

## 🎓 Academic Context

- **Course**: CMPE 256 - Recommender Systems
- **University**: San José State University  
- **Semester**: Fall 2025
- **Hackathon**: November 01-02, 2025

---

## 📞 Support

**Professor**: Chandrasekar Vuppalapati  
**Email**: chandrasekar.vuppalapati@sjsu.edu

---

**Made with ❤️ for SJSU CMPE 256**
