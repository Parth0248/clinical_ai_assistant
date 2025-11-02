# 🚀 Clinical AI Assistant - Quick Start Guide

## Get Started in 5 Minutes!

### Step 1: Install Dependencies (1 minute)

```bash
pip install -r requirements.txt
```

### Step 2: Get Groq API Key (2 minutes)

1. Visit [console.groq.com](https://console.groq.com)
2. Sign up (free)
3. Create API key
4. Copy the key

### Step 3: Set API Key (30 seconds)

```bash
export GROQ_API_KEY='your-api-key-here'
```

### Step 4: Run (30 seconds)

```bash
python app.py
```

### Step 5: Open Browser

Navigate to: **http://localhost:8000**

---

## 🎮 How to Use

1. **View Sample Queries** in the left sidebar
2. **Click a Query** or type your own
3. **Get Answer** with source citations
4. **Check Sources** - see which trials and papers were used

---

## ✅ Verify Installation

Test if everything works:

```python
python -c "from clinical_assistant import ClinicalAIAssistant; print('✓ All good!')"
```

---

## 📝 Example Query

Try asking:

```
What are the best algorithms for heart attack prediction?
```

Expected response will cite:
- Clinical trials (NCT numbers)
- IEEE research papers
- Specific algorithms (SVM, KNN, etc.)

---

## 🛠️ Common Issues

**Problem**: "GROQ_API_KEY not set"
**Solution**: Run `export GROQ_API_KEY='your-key'`

**Problem**: Slow first response
**Solution**: Normal - models load on first query

**Problem**: "Module not found"
**Solution**: Run `pip install -r requirements.txt`

---

## ⚡ One-Line Setup

```bash
pip install -r requirements.txt && export GROQ_API_KEY='your-key' && python app.py
```

---

**Ready to go! 🎉**
