# RASA-Customer-Support-Chatbot-Using-RAG

A customer support chatbot built with **RASA** for dialogue management and **RAG (Retrieval-Augmented Generation)** for context-aware responses.

---

## Step 1: Set Up Virtual Environments

This project requires two separate Python environments:

- **RASA environment** (Python 3.8)  
- **FastAPI RAG microservice environment** (latest Python version)  

Use two terminals—one for each environment.

### 1. RASA Environment (Python 3.8)

This environment is used for running RASA.

**Create the environment:**

```bash
python3.8 -m venv rasa38
````

**Activate the environment:**

```bash
source rasa38/bin/activate
```

Dependencies for RASA are listed in `requirements_rasa.txt`.

---

### 2. FastAPI RAG API Environment (Latest Python)

This environment runs the Retrieval-Augmented Generation (RAG) API with FastAPI.

**Create the environment:**

```bash
virtualenv ~/.rag
```

**Activate the environment:**

```bash
source ~/.rag/bin/activate
```

Dependencies for this service are listed in `requirements.txt`.

---

## Step 2: Run the RAG Microservice

After activating the FastAPI environment, start the service:

```bash
uvicorn api:app --reload
```

The API will be available locally, with endpoints such as `/rag_query` that can be tested using `curl`, Postman, or via RASA custom actions.

---

## Step 3: Install Python 3.8 for RASA

RASA requires Python 3.8. If not already available, install it:

```bash
# 1. Update system
sudo apt-get update

# 2. Install dependencies
sudo apt-get install software-properties-common -y

# 3. Add deadsnakes PPA
sudo add-apt-repository ppa:deadsnakes/ppa -y

# 4. Install Python 3.8 and venv
sudo apt-get install python3.8 python3.8-venv python3.8-dev -y
```

**Verify the installation:**

```bash
python3.8 --version
```

---

## Step 4: Train the RASA Model

Activate the RASA environment and run:

```bash
rasa init
rasa train
```

---

## Step 5: Run RASA Action Server

Custom actions (for example, calls to the RAG API) are served through the action server:

```bash
rasa run actions
```

---

## Step 6: Start the Chatbot

Run the chatbot shell to interact with the assistant:

```bash
rasa shell
```

---

This setup separates **dialogue management (RASA)** and **knowledge retrieval/answer generation (FastAPI + RAG)**, making the system modular and easier to extend.

