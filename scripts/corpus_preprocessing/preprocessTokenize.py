import os
from pathlib import Path
from tokenizers import Tokenizer

import argparse

tokenDir = Path("./tokenizers/")
dataDir = Path("./tokenizedBabyLM/")

inputDir = Path("./processedBabylm100M/")
paths = {"train": inputDir / "train/",
         "valid": inputDir / "dev/",
         "test": inputDir / "test/"
         }

parser = argparse.ArgumentParser()

parser.add_argument('--vsize', type=int,
                       help='the vocab size of tokenizer to use')

args = parser.parse_args()

# get the tokenizer of the right vocab size
if not args.vsize:
    print("Must choose a size for tokenizer")
else:
    tokFile = "tokenizer{}.json".format(args.vsize)
    tokenizer = Tokenizer.from_file(str(tokenDir / tokFile))

    print("Begin using tokenizer", tokFile, "...")

    dataFolder = dataDir / tokFile.strip(".json")

    # Create a data folder to store the train, valid, test, and vocab files
    dataFolder.mkdir(parents=True, exist_ok=True)

    # Create vocab.txt file using all the possible token of the tokenizer
    vocab = tokenizer.get_vocab().keys()
    with open(dataFolder / "vocab.txt", "w") as f:
        f.write("\n".join(vocab))

    for split, path in paths.items():
        print("Creating", split, "file...")
        out = []
        for filepath in path.iterdir():
            print(split, filepath)
            with open(filepath) as filepath_f:
                out.append(filepath_f.read())

        print("\tStart tokenizing...")

        # encode the files by batches (each batch is a txt file) 
        batches = []
        encoded = tokenizer.encode_batch(out)
        for x in encoded:
            batches.append(" ".join(x.tokens))
        print("\tFinished tokenizing")    

        # maintain linebreaks in out file
        lines = []
        for batch in batches:
            sep = [x.lstrip() + "\n" for x in batch.rstrip('Ċ').split('Ċ')]
            lines += sep

        print("\tStart writing to file...")

        with open(dataFolder / ("{}.txt".format(split)), "w") as out_f:
            out_f.writelines(lines)

        print("\tFinish writing to file")
