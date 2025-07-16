from transformers import MT5ForConditionalGeneration, MT5Tokenizer
import torch
from torch.utils.data import DataLoader
import pandas as pd

from dataset import SigmorphonInflectionDataset

import argparse
from pathlib import Path
# -- parse arguemnts --
parser = argparse.ArgumentParser()

parser.add_argument('--model', type=str, required=True)
parser.add_argument('--lang', type=str, required=True)

args = parser.parse_args()
args_dict = vars(args)

lang       = args_dict['lang']
model_name = args_dict['model']


# -- load model and dataset --
print("Loading model")
model = MT5ForConditionalGeneration.from_pretrained(model_name)

print("Loading tokenizer")
tokenizer = MT5Tokenizer.from_pretrained(model_name)

print("Loading dataset")
testset = SigmorphonInflectionDataset(f"../data/{lang}.tst", tokenizer)
dataloader = DataLoader(testset, batch_size=1, shuffle=False, num_workers=0)


# -- get results --
result = pd.DataFrame(columns=['lemma', 'msd', 'target', 'predicted'])
model.eval()
for sample in dataloader:
    input = sample['input_ids']
    target = sample['labels']
    
    # -- get prediction --
    pred = model.generate(input)
    
    ## -- convert embeddings to words --
    input   = tokenizer.batch_decode(input, skip_special_tokens=False)[0].replace(tokenizer.pad_token, '').replace(tokenizer.eos_token, '')
    target  = tokenizer.batch_decode(target, skip_special_tokens=True)[0].replace(tokenizer.pad_token, '').replace(tokenizer.eos_token, '')
    pred    = tokenizer.batch_decode(pred, skip_special_tokens=True)[0].replace(tokenizer.pad_token, '').replace(tokenizer.eos_token, '')
    
    # -- split lemma and msd --
    print(input)
    msd, lemma = input.split('<MSD_SEP>')
    
    target = tokenizer.convert_tokens_to_string(target)
    pred   = tokenizer.convert_tokens_to_string(pred)

    result.loc[len(result)] = {'lemma': lemma, 'msd': msd, 'target': target, 'predicted': pred}


# -- create path if non-existent
path = Path(f"./results/{model_name}-{lang}.csv")
path.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(path, index=False)
