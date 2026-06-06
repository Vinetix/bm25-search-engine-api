from fastapi import FastAPI
import pandas as pd
import json
import ast
import math

print("Booting up search engine...")

common_words = {"a","an","the","in","on","at","to","with","by","for","from","and","but","or","so","yet","because","i","me","him","my","his","her","she","he","it","they",
                "them","their","we","us","is","am","are","was","were","be","been","do","does","did","has","have","had","our","your","yours","its","of","as"}

#Loading the corpus and building frequency dictionaries
df = pd.read_csv(r'toy.csv', header=None, names=['pid', 'query', 'tokenized_list'])
df['tokenized_list'] = df['tokenized_list'].apply(ast.literal_eval) #converting string into list
n_rows = df.shape[0]

word_count = {} #has No of words in a document
word_freq_pid = {} #has No of times a word occurs in a document

for row in df.itertuples():
    for word in row.tokenized_list:
        word_count[row.pid] = word_count.get(row.pid, 0) + 1

        if word not in word_freq_pid:
            word_freq_pid[word] = {}
        
        word_freq_pid[word][row.pid] = word_freq_pid[word].get(row.pid, 0) + 1

#Calculating average document length
total_dl = sum(word_count.values())
avg_dl = total_dl / n_rows

#Loading invertex index
with open("inverted_index.json", "r") as f:
    inverted_index = json.load(f)

#Calculating IDF(inverse document frequency)
idf_dict = {}
for word in inverted_index.keys():
    dF = len(list(inverted_index.get(word)))
    idf = math.log((n_rows - dF + 0.5) / (dF + 0.5) + 1)
    idf_dict[word] = idf

print("Engine ready!")

#API Initialization
app = FastAPI(title="Vineet's Search Engine API", description="A custom BM25 Information Retrieval system")

#Endpoint
@app.get("/search")
def search(q: str):
    #Generating token list from the query string
    lower_query = q.lower()
    cleaned_query = "".join(char for char in lower_query if char.isalnum() or char.isspace()) #removing punctuations
    filtered_tokens = [word for word in cleaned_query.split() if word not in common_words] #removing stop words

    scores = {} #BM25 scores
    query_pids = {} #pids of words in query

    for word in filtered_tokens:
        query_pids[word] = inverted_index.get(word)

    for word, pids in query_pids.items():
        if pids != None:
            for pid in list(pids):
                if pid not in scores:
                    scores[pid] = 0
                
                tf = word_freq_pid[word][pid] #Number of times the word appears in the document
                doc_len = word_count[pid]
                
                scores[pid] += idf_dict[word] * ((tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * (doc_len / avg_dl)))) #applying BM25 formula
    
    sorted_results = sorted(scores.items(), key=lambda item: item[1], reverse=True) #Sorting pids based on bm25 scores
    ranked_pids = [item[0] for item in sorted_results] # getting list of the sorted pids
    
    return {
        "query": q,
        "tokens_searched": filtered_tokens,
        "results": ranked_pids
    }