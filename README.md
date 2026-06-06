# 🔍 BM25 Search Engine API

A fully custom Information Retrieval web API built from scratch in Python. This engine ingests raw text data, builds an inverted index, and ranks search results using the industry-standard **BM25 algorithm**. The backend is served via **FastAPI**.

## 🚀 Features
* **Custom NLP Pipeline:** Normalizes text, strips punctuation, and filters stop-words using pure Python (no black-box libraries).
* **O(1) Inverted Index:** Pre-calculates term frequencies and document mappings for instant lookup.
* **BM25 Ranking Math:** Implements Inverse Document Frequency (IDF) and Document Length penalties to heavily out-perform standard term-frequency counting.
* **FastAPI Microservice:** Exposes a `/search` endpoint that returns ranked Document IDs in milliseconds.
* **Evaluated Accuracy:** Benchmarked using Mean Reciprocal Rank (MRR).

## 🛠️ Tech Stack
* **Language:** Python
* **Data Processing:** Pandas
* **Web Framework:** FastAPI, Uvicorn
* **Math:** Built-in `math` library for IDF and logarithmic scoring.
* **JSON:** Built-in `json` library for generating required json files.

## 💻 How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/Vinetix/bm25-search-engine-api.git](https://github.com/Vinetix/bm25-search-engine-api.git)

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt

3. Start the server:
   ```bash
   uvicorn main:app --reload

4. Test the API by navigating to the interactive Swagger UI:
   http://localhost:8000/docs

## 📊 Example API Response
      {
	"query": "python data",
  	"tokens_searched": ["python", "data"],
  	"results": [
    	  1004,
    	  1002
  	]
       }
