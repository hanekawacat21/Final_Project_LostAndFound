import re 
from typing import Set

def preprocess_text(raw_text: str, stopwords: Set[str]) -> Set[str]:
    # lowercase everything and swap any punctuation for spaces, so "Hydro-Flask!" becomes "hydro flask"
    cleaned = re.sub(r"[^a-z0-9]+", " ", raw_text.lower())
    words = cleaned.split()
    tokens = set()

    # single words first, skipping the filler ones like "my" and "the"
    for word in words: 
        if word not in stopwords:
            tokens.add(word)

    # then pairs of neighbors, like "water bottle" -> water_bottle
    # i use the full word list here (not the filtered one) so two words only pair up if they were really next to each other
    # and both have to be real words, otherwise "bag of black" would make a silly pair
    for w1,w2 in zip(words, words[1:]): 
        if w1 not in stopwords and w2 not in stopwords: 
            tokens.add(f"{w1}_{w2}")      

    # a set means no duplicates, and an empty or all-stopword text just gives back an empty set
    return tokens

        
