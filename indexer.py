import pandas as pd
import json

df = pd.read_csv(r'toy_collection.tsv',sep='\t',names=['pid','passage'],header=None)

common_words = {"a","an","the","in","on","at","to","with","by","for","from","and","but","or","so","yet","because","i","me","him","my","his","her","she","he","it","they",
                "them","their","we","us","is","am","are","was","were","be","been","do","does","did","has","have","had","our","your","yours","its","of","as"}

def process_text(sentence: str):
    lower_sentence = sentence.lower() #lowercase
    
    cleaned_string = "".join(char for char in lower_sentence if char.isalnum() or char.isspace()) #remove punctuations
    
    #Tokenize and remove stop words
    filtered_tokens = [word for word in cleaned_string.split() if word not in common_words]
    
    return filtered_tokens

df['tokenized_list'] = df['passage'].apply(process_text)
df.to_csv(r'toy.csv',index=False,header=None)

inverted_index = {}

for row in df.itertuples():
    for word in row.tokenized_list:
        inverted_index.setdefault(word,set()).add(row.pid) #creating values in dict as set to get unique pids for each word

json_map = {key:list(value) for key,value in inverted_index.items()} #changing the values to list(iterable) for conversion to json file

with open("inverted_index.json","w") as file:
    json.dump(json_map,file,indent=4)