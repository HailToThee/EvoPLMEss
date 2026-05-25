# EvoPLMEss
Implement of EvoPLMEss

## Large files(Notice)

This repository uses Git LFS to store large files such as `embedding.tar.gz`.

Before cloning or pulling this repository, please install Git LFS:

```bash
git lfs install
```
Then clone the repository as usual
```bash
git clone git@github.com:HailToThee/EvoPLMEss.git
cd EvoPLMEss
git lfs pull
```
## Environment
Python 3.11.13
```bash
conda env create -f envs.yml
conda activate envs
```
## Usage
```bash
#1. make sure you have installed the required packages in requirements.txt
#2. tar the data

tar -zxvf embedding.tar.gz

python main_origin.py
```

## Use your own data:
You should generate the according embeddings using the same method as described in the paper.
replace the name of the generated PSSM and ESM feature with the name described in the main_origin.py, and then run the main_origin.py to get the results.
