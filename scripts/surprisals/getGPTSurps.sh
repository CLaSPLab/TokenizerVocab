#!/bin/bash
#SBATCH --job-name=tokenize_corpora          # Job name (last name + short, descriptive tag-line is probably best!)
#SBATCH --output=logs/corpora_output.txt     # Standard output file (the logs folder needs to exist already!)
#SBATCH --error=logs/corpora_error.txt       # Standard error file
#SBATCH --nodes=1                            # Number of nodes (You really should keep this 1)
#SBATCH --ntasks-per-node=1                  # Number of tasks per node (also probably keep this 1)
#SBATCH --cpus-per-task=8                    # Number of CPU cores per task (8 is probably unnecessary honestly. Should benchmark to find a sensible number...)
#SBATCH --time=48:00:00                      # Maximum runtime (D-HH:MM:SS works, but you can also be lazy like me and )
#SBATCH --mail-type=END                      # Send email at job completion (If you'd like these kinds of updates! Honestly not sure if this works on this machine yet...)
#SBATCH --mail-user=sarehall@macalester.edu  # Email address for notifications

# From here on out, code that runs the job you want. Here I'm running a python script with some command-line args.
# Note the python "-u" flag, which unbuffers the stdout/stderr streams so if something goes wrong everything is still
# logged to the files specified above! 
python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab4257/ptorch/state-10-428.pt --vocab_size 4257 --corpus_path nsc/ --out_path nsc/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer4257/
python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab8257/ptorch/state-10-508.pt --vocab_size 8257 --corpus_path nsc/ --out_path nsc/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer8257/
python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab20257/ptorch/state-10-378.pt --vocab_size 20257 --corpus_path nsc/ --out_path nsc/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer20257/
python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab50257/ptorch/state-10-98.pt --vocab_size 50257 --corpus_path nsc/ --out_path nsc/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer50257/

python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab4257/ptorch/state-10-428.pt --vocab_size 4257 --corpus_path geco/ --out_path geco/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer4257/
python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab8257/ptorch/state-10-508.pt --vocab_size 8257 --corpus_path geco/ --out_path geco/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer8257/
python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab20257/ptorch/state-10-378.pt --vocab_size 20257 --corpus_path geco/ --out_path geco/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer20257/
python -u scripts/get_gpt2_surps.py --model_path ./train_gpt2s/models/vocab50257/ptorch/state-10-98.pt --vocab_size 50257 --corpus_path geco/ --out_path geco/gpt2_surps/ --train_path tokenizedBabyLM/tokenizer50257/
