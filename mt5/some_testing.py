from dataset import SigmorphonInflectionDataset
from transformers import MT5Tokenizer
from torch.utils.data import DataLoader
import pandas as pd
tokenizer   = MT5Tokenizer.from_pretrained('mt5google/mt5-base-pol/checkpoint-800')
dataset = SigmorphonInflectionDataset('../data/pol.trn', tokenizer)
dataloader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)

for sample in dataloader:
    input = sample['input_ids']
    target = sample['labels']
    input_word = tokenizer.batch_decode(input, skip_special_tokens=True)
    target_word = tokenizer.batch_decode(input, skip_special_tokens=True)
    print(input_word)
    print(target_word)