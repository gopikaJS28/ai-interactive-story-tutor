# 📚 AI Interactive Story Tutor

**A locally hosted AI reading companion for children that uses LangChain, Ollama (Phi-3), and RAG to deliver interactive storytelling and personalized comprehension feedback.**

## 🚀 Project Overview

This project implements a friendly AI tutor designed to help children improve their reading comprehension. Unlike generic chatbots, this system uses a "Guided Tutor" persona that follows strict pedagogical rules to gently correct answers and encourage the child.

The project demonstrates three advanced Local LLM techniques:
1.  **Prompt Engineering:** Using strict persona and guidance rules for interactive chatting.
2.  **RAG (Retrieval-Augmented Generation):** Using Vector Databases to retrieve story facts accurately.
3.  **Fine-Tuning (PEFT/LoRA):** Training a small model (Phi-3) to "memorize" a specific story.

## 🛠️ Tech Stack

* **Language:** Python
* **LLM Backend:** [Ollama](https://ollama.com/) (running `phi3:mini`)
* **Orchestration:** [LangChain](https://www.langchain.com/)
* **Vector Database:** ChromaDB
* **Embeddings:** `mxbai-embed-large` (via Ollama)
* **Fine-Tuning:** Unsloth, PyTorch, Hugging Face Transformers (PEFT/LoRA)

## 📂 Project Structure

| File | Description |
| :--- | :--- |
| `main.py` | **The Core App.** Runs the interactive session where the AI reads the "Mildred Hubble" story and quizzes the user. |
| `vector.py` | **RAG Module.** Ingests the `rabbit_story_dataset.csv`, creates embeddings, and stores them in a local ChromaDB for retrieval. |
| `try.py` | **Training Script.** Fine-tunes the Phi-3 model using LoRA (Low-Rank Adaptation) to learn the Rabbit story natively. |
| `rabbit_story_dataset.csv` | **Dataset.** Contains Q&A pairs regarding the Rabbit story used for training and RAG. |
| `requirements.txt` | **Dependencies.** List of required Python libraries. |

## ⚙️ Prerequisites

1.  **Python 3.10+** installed.
2.  **Ollama** installed and running.
3.  **Pull the necessary models:**
    ```bash
    ollama pull phi3:mini
    ollama pull mxbai-embed-large
    ```

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Create a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: If you intend to run `try.py` (Fine-tuning), you will also need to install PyTorch and Unsloth tailored to your GPU. Please refer to the [Unsloth installation guide](https://github.com/unslothai/unsloth).*

## 📖 Usage

### 1. Run the Interactive Tutor (Main Application)
This launches the chat session about "Miss Cackle’s Academy for Witches."
```bash
python main.py
