# 🚀 DatascienceAI
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react" />
  <img src="https://img.shields.io/badge/TypeScript-Frontend-3178C6?logo=typescript" />
  <img src="https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange" />
  <img src="https://img.shields.io/badge/AI-Ollama-black" />
</p>

---

### AI-Powered Automated Data Science Platform

Transform natural language prompts into automated data science workflows.

DatascienceAI is a full-stack AI-powered platform designed to automate the data science lifecycle, from dataset discovery and preprocessing to exploratory data analysis, feature engineering, machine learning, model evaluation and predictions.

The goal is to make data science workflows easier, faster and more accessible through intelligent automation.

---

## ✨ Key Features

### 🤖 AI-Powered Data Science
- Natural language-driven data analysis.
- Local LLM integration using Ollama.
- AI-assisted workflow planning and explanations.

### 📊 Automated Dataset Discovery
- Discover datasets from supported public sources.
- Dataset inspection and selection.
- Automated dataset collection.

### 🧹 Data Preprocessing
- Missing-value handling.
- Duplicate detection.
- Data cleaning and transformation.
- Preparation of datasets for machine learning.

### 📈 Exploratory Data Analysis
- Statistical summaries.
- Correlation analysis.
- Data distribution analysis.
- Automated visualizations.

### ⚙️ Feature Engineering
- Feature transformation.
- Feature selection.
- Machine learning feature preparation.

### 🧠 Automated Machine Learning
- Automated model training.
- Multiple classification and regression algorithms.
- Model comparison.
- Best-model selection.

### 🎯 Model Evaluation
- Accuracy and classification metrics.
- Regression evaluation.
- Cross-validation.
- Feature importance analysis.

### 🔮 Prediction System
- Single-record predictions.
- Batch predictions.
- Prediction history.
- CSV and JSON exports.

### 📄 Automated Reporting
- PDF report generation.
- Structured JSON reports.
- CSV exports.
- Analysis visualizations.

### 💬 AI Assistant
- Data science explanations.
- Coding assistance.
- Workflow planning.
- AI-powered debugging assistance.

---

## 🏗️ System Architecture

```text
                 DatascienceAI
                       |
              Natural Language Prompt
                       |
                AI Workflow Engine
                       |
             Dataset Discovery Engine
                       |
                Data Collection
                       |
               Data Preprocessing
                       |
             Exploratory Data Analysis
                       |
                Feature Engineering
                       |
               Automated ML Engine
                       |
                Model Evaluation
                       |
                Best Model Selection
                       |
                  Predictions
                       |
             Reports & Visualizations
                       |
                 Results Dashboard
```

---

## 🛠️ Technology Stack

### Frontend
- React
- TypeScript
- Vite
- CSS
- Lucide React

### Backend
- Python
- FastAPI
- SQLite
- SQLAlchemy

### AI and Machine Learning
- Ollama
- Python
- Pandas
- NumPy
- Scikit-learn

### Data Visualization and Reporting
- Matplotlib
- ReportLab

### Testing
- Pytest
- Vitest
- React Testing Library

### Development Tools
- Visual Studio Code
- Git
- GitHub

---

## 📁 Project Structure

```text
DatascienceAI/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── context/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── types/
│   │   ├── App.tsx
│   │   └── styles.css
│   ├── package.json
│   └── vite.config.ts
│
├── backend/
│   ├── agents/
│   ├── ai/
│   ├── api/
│   ├── core/
│   ├── data/
│   ├── ml/
│   ├── reporting/
│   ├── services/
│   ├── tests/
│   └── main.py
│
├── storage/
├── logs/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/vandhana14-source/datascienceai.git

cd datascienceai
```

### 2. Backend Setup

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables using `.env.example` as a reference.

### 3. Start Backend

```powershell
cd backend

python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Backend API:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 4. Frontend Setup

Open another terminal:

```powershell
cd frontend

npm install

npm run dev
```

Frontend:

```text
http://127.0.0.1:5173
```

### 5. Local AI Setup

Install Ollama and configure the required models:

```bash
ollama pull llama3.2:latest

ollama pull qwen3.5:4b

ollama pull qwen2.5-coder:7b
```

Start Ollama before using local AI features.

---

## 🧪 Testing

### Backend

```powershell
cd backend

pytest -v
```

### Frontend

```powershell
cd frontend

npm test
```

### Production Build

```powershell
npm run build
```

---

## 🗺️ Development Roadmap

- [x] Automated dataset collection
- [x] Feature engineering and selection
- [x] Automated machine learning
- [x] Model evaluation and selection
- [x] Prediction system
- [x] Automated report generation
- [x] Frontend and backend integration
- [ ] Complete deployment and optimization
- [ ] Automatic project-specific dashboards
- [ ] Enhanced reporting and visualization
- [ ] Production deployment

---

## 🎯 Project Vision

The long-term vision of DatascienceAI is to build an intelligent data science platform that can automate repetitive analytical tasks and help users move from raw datasets to meaningful machine learning results using natural language.

---

## 👩‍💻 Author

**Vandhana**

B.Tech – Artificial Intelligence and Data Science

GitHub: [@vandhana14-source](https://github.com/vandhana14-source)

---

## ⭐ Support

If you find this project interesting, consider giving the repository a star!

**Built with Python, React, Machine Learning and AI.**
---

## ??? Application Screenshots

### Main Dashboard
![DatascienceAI Dashboard](screenshots/dashboard.png)

### Dataset Explorer
![Dataset Explorer](screenshots/dataset-explorer.png)

### Exploratory Data Analysis
![Analysis](screenshots/analysis.png)

### Machine Learning Models
![Models](screenshots/models.png)

### Google Authentication
![Login](screenshots/login.png)

---

---

## ??? Application Screenshots

### Main Dashboard
![DatascienceAI Dashboard](screenshots/dashboard.png)

### Dataset Explorer
![Dataset Explorer](screenshots/dataset-explorer.png)

### Exploratory Data Analysis
![Analysis](screenshots/analysis.png)

### Machine Learning Models
![Models](screenshots/models.png)

### Google Authentication
![Login](screenshots/login.png)

---
