# RAGProject-CRAG-pdf-Assistant# 📚 Corrective RAG (CRAG) Document Assistant

**Agentic AI System for Hallucination-Free Document Q&A**  
An advanced, self-correcting Machine Learning pipeline transitioning from a standard RAG script to a fully decoupled, agentic microservices architecture.

[![Live App](https://img.shields.io/badge/Live_App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)](https://crag-pdf-assistant.streamlit.app/)
[![API Backend](https://img.shields.io/badge/API_Backend-FastAPI-009688?style=for-the-badge&logo=fastapi)](https://ragproject-crag-pdf-assistant-b7bfe70d.fastapicloud.dev/docs)

## 📌 Overview
This project is an intelligent Document Q&A system designed to eliminate the most common flaw in Generative AI: **Hallucinations**. By utilizing a Corrective Retrieval-Augmented Generation (CRAG) approach, the agent reads uploaded PDFs, retrieves relevant context, generates answers, and mathematically audits its own output. 

Built with LangGraph, Groq (Llama-3.1), and Google Gemini Embeddings, the project emphasizes strict factual grounding, AI safety, and **production-grade software architecture**.

## 🏗️ System Architecture (Microservices Upgrade)
To mimic real-world enterprise environments, the application is structured as a decoupled, two-part microservice architecture:
* **The Backend (FastAPI):** A dedicated RESTful API hosted on **FastAPI Cloud**. It handles vector database creation, embedding generation, and orchestrates the complex LangGraph state machine.
* **The Frontend (Streamlit):** A lightweight client UI hosted on **Streamlit Community Cloud**. It manages user session states, file uploads, and sends JSON payloads to the API via HTTP POST requests while handling cloud timeouts gracefully.
* **Why this matters:** This separation of concerns offloads heavy AI computation to the backend, keeps the UI lightning-fast, and makes the CRAG API accessible to other web, mobile, or enterprise applications.

## 🧠 Agentic Workflow & Hallucination Prevention

**1. The Baseline RAG Problem**
* **The Problem:** Standard RAG pipelines blindly retrieve text and pass it to an LLM. If the retrieved text is irrelevant, or if the LLM relies on its internal training data instead of the document, it hallucinates—presenting false information as fact.

**2. The Corrective Agent (LangGraph State Machine)**
* Instead of a linear pipeline, I implemented a cyclic, state-driven agent using LangGraph.
* **The Fix:** 
  * **Document Grader:** Before generation, the LLM evaluates the retrieved ChromaDB chunks. Irrelevant chunks are discarded to prevent context poisoning.
  * **The Auditor Node:** After an answer is generated, an independent JSON-parsing LLM node audits the text against the source document.
  * **Self-Correction:** If a hallucination is detected, the agent blocks the output, passes a strict warning prompt to the generator, and rewrites the answer (capped at 3 retries to prevent infinite looping and cloud timeouts).

## 🚀 Key Features

* **Intelligent Query Routing:** Automatically classifies whether a user is asking a general conversational question or specifically querying the PDF, saving computing resources on standard greetings.
* **Lightweight Cloud Optimization:** Swapped heavy local HuggingFace embeddings for the **Google Gemini API**, reducing server memory usage to near-zero and allowing deployment on free-tier cloud environments.
* **Automated Hard-Drive Management:** Implemented strict `try/finally` blocks and `tempfile` management in the API to automatically wipe cached PDFs, preventing server storage leaks.
* **Interactive Chat UI:** A highly intuitive frontend utilizing Streamlit's `st.session_state` to maintain chat history seamlessly across container reruns.

## 💻 Local / Offline Usage
For users who want to test the LangGraph agent offline on their local machines without running the full FastAPI/Streamlit microservices, a standalone script is provided.

1. Ensure you have your own **Groq API Key** (and Gemini API key if using cloud embeddings locally).
2. Set your API keys in your local environment.
3. Run the `agent.py` script.
4. The script uses the provided `temp.pdf` as a sample document to execute the retrieval and grading workflow.
5. You can view the `Agent_Graph.png` file for a visual diagram of how the LangGraph nodes communicate during this local execution.

## 🛠️ Tech Stack

* **Language:** Python
* **Backend Framework:** FastAPI, Pydantic
* **Frontend Framework:** Streamlit, Requests
* **AI & Orchestration:** LangChain, LangGraph, Groq API (Llama-3.1-8b)
* **Embeddings & VectorDB:** Google Gemini API (`gemini-embedding-2-preview`), ChromaDB
* **Cloud Infrastructure:** FastAPI Cloud (API backend), Streamlit Community Cloud (UI frontend)

## 📂 Project Structure

```text
├── backend/
│   ├── api.py                 # FastAPI server and LangGraph agent logic
│   └── requirements.txt       # Backend dependencies (fastapi, langgraph, chromadb...)
├── frontend/
│   ├── app.py                 # Streamlit UI client and chat state management
│   └── requirements.txt       # Frontend dependencies (streamlit, requests)
├── .gitignore                 # Git ignore file
├── Agent_Graph.png            # Visual diagram of the LangGraph state machine
├── agent.py                   # Standalone Python script for local offline usage
├── temp.pdf                   # Sample PDF for testing the offline agent
└── README.md                  # Project documentation
