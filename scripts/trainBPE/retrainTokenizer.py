from tokenizers import (
    decoders,
    models,
    pre_tokenizers,
    processors,
    trainers,
    Tokenizer,
)
import os
from pathlib import Path
from umLabeller import UniMorphLabeller
from pprint import pprint as pp

MAXSIZE = 50257
MINSIZE = 257
rootDir = "./processedBabylm100M/train/"
resDir = "./tokenizers/"

def tokenizerSetup(filename, size, rootDir):
    try:
        # Check to see if there is a presaved tokenizer
        tokenizer = Tokenizer.from_file(filename)
    except:
        # Otherwise, train the tokenizer
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(vocab_size=size, 
                                      special_tokens=["<|endoftext|>"])
        tokenizer.train([str(path) for path in Path(rootDir).iterdir()], 
                        trainer=trainer)
        tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.save(filename)
    
    return tokenizer

def diffSizeTokenizerTrain(MINSIZE, MAXSIZE, rootDir, resDir):
    for i in range(MINSIZE, MAXSIZE+1, 500):
        print("     Begin training tokenizer with vocab size", str(i))
        tokenizer = tokenizerSetup(resDir + "tokenizer" + str(i) + ".json", i, rootDir)
        print("     Finished", str(i))
        print("\n")

if __name__ == "__main__":
    Path(resDir).mkdir(parents=True, exist_ok=True)
    diffSizeTokenizerTrain(MINSIZE, MAXSIZE, rootDir, resDir)

    



