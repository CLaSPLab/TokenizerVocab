import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

import argparse

import sys

sys.path.append("./train_gpt2s/")

from dictionary_corpus import *
from tokenizers import Tokenizer
import transformers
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

# Load GPT2-small model
config_kwargs = {"vocab_size": vocab_size}
config = transformers.AutoConfig.from_pretrained(args.pretrained_arch, **config_kwargs)
model = transformers.AutoModelForCausalLM.from_config(config)

model_state = torch.load(Path(args.model_path), 
                         map_location=device)
model.load_state_dict(model_state["model"])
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
        print("processing {}".format(file))

        if file.is_dir(): continue
        with open(file, "r") as _:
            inp = _.readlines()

        for sentence in inp:
            sentence = tokenizer.encode(sentence.lower()).tokens
            input = torch.tensor([dictionary.word2idx[w] for w in sentence])     
            input = input.to(device)
        
            out = model(input.view(1, -1))
            out = out.logits[0] # ignore batch since we always have bsz 1

            # Take the output of the prev word and look up the id of the current word
            for (i, word_idx) in enumerate(input):
                if i > 0:
                    outRow = {}
                    prev = sentence[i-1] 
                    word = sentence[i]
                    surp = -F.log_softmax(out[i-1], dim=-1)[word_idx].item()
                    outRow["text"] = textId
                    outRow["token"] = word
                    outRow["prev"] = prev
                    outRow["score"] = surp
                    outRow["EOW_corr"] = np.log(sum(F.softmax(out[i].cpu(), dim=-1) * new_words)).item()
                    outRows.append(outRow)
                else:
                    outRow = {"text": textId, "token": sentence[i], "prev": "<s>", "score": 0, "EOW_corr":0}
                    outRows.append(outRow)

# write out to csv
fieldnames = ["text", "prev", "token", "score", "EOW_corr"]
with open(out_path / "{}_gpt2.csv".format(vocab_size), "w") as out_f:
    writer = csv.DictWriter(out_f, fieldnames = fieldnames)
    writer.writeheader()
    writer.writerows(outRows)

