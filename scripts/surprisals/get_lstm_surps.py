import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

import argparse

import sys
sys.path.insert(0, "./colorlessgreenRNNs/src/language_models")
from dictionary_corpus import Dictionary
from model import RNNModel

from tokenizers import Tokenizer
import pandas as pd
import csv
import os
from pathlib import Path


parser = argparse.ArgumentParser()

parser.add_argument("--pretrained_arch", type=str, default="gpt2")
parser.add_argument("--model_path", type=str)
parser.add_argument("--train_path", type=str)
parser.add_argument("--vocab_size", type=int)
parser.add_argument("--corpus_path", type=str)
parser.add_argument("--out_path", type=str)
parser.add_argument("--tokenizer_dir", type=str, default="./tokenizers/")

args = parser.parse_args()

def indexify(word):
    """ Convert word to an index into the embedding matrix """
    if word not in dictionary.word2idx:
        print("Warning: {} not in vocab".format(word))
    return dictionary.word2idx[word] 
    
# Select device
device = torch.device('cpu')
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
    device = torch.device('mps')

# Load vocab
vocab_size = args.vocab_size

dictionary = Dictionary(args.train_path)
w2idx = dictionary.word2idx

# Pimentel correction
new_words = np.zeros(len(w2idx))
for tok, idx in w2idx.items():
    if tok[0] == 'Ġ':  
        new_words[idx] = 1.0

# Load LSTM model
model = torch.load(args.model_path, 
                  map_location=device) 
model = model.to(device)
model.eval()

# Read in the NSC files by default, read in the Provo Corpus is specified
corpus_path = Path(args.corpus_path)
out_path = Path(args.out_path)

out_path.mkdir(exist_ok=True, parents=True)

# Get tokenizer
tokFile = "tokenizer{}.json".format(vocab_size)
tokenizer = Tokenizer.from_file(args.tokenizer_dir + tokFile)

with torch.no_grad():

    outRows = []

    for file in corpus_path.iterdir():
        textId = file.parts[-1].lstrip("text_").rstrip(".txt")
        if file.is_dir(): continue

        with open(file, "r") as _:
            inp = _.readlines()

        for sentence in inp:
            sentence = tokenizer.encode(sentence.lower()).tokens
            input = torch.LongTensor([indexify(w) for w in sentence])
        
            input = input.to(device)
        
            out, _ = model(input.view(-1, 1), model.init_hidden(1))

            # Take the output of the prev word and look up the id of the current word
            for (i, word_idx) in enumerate(input):
                if i > 0:
                    outRow = {}
                    prev = sentence[i-1] 
                    word = sentence[i]
                    surp = -F.log_softmax(out[i-1], dim=-1).view(-1)[word_idx].item()
                    outRow["text"] = textId
                    outRow["token"] = word
                    outRow["context"] = prev
                    outRow["score"] = surp
                    outRow["EOW_corr"] = np.log(sum(F.softmax(out[i].view(-1).cpu(), dim=-1) * new_words)).item()
                    outRows.append(outRow)
                else:
                    outRow = {"text": textId, "token": sentence[i], "context": "<s>", "score": 0, "EOW_corr":0}
                    outRows.append(outRow)

# write out to csv
fieldnames = ["text", "context", "token", "score", "EOW_corr"]
with open(out_path / "{}_lstm.csv".format(vocab_size), "w") as out_f:
    writer = csv.DictWriter(out_f, fieldnames = fieldnames)
    writer.writeheader()
    writer.writerows(outRows)

