from transformers import MT5ForConditionalGeneration, MT5Tokenizer, Seq2SeqTrainingArguments, Seq2SeqTrainer, EarlyStoppingCallback
import evaluate
import editdistance
import numpy as np
import argparse

from dataset import SigmorphonInflectionDataset

# -- parse args --
parser = argparse.ArgumentParser()
parser.add_argument("--lang", type=str, required=True)
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--experiment_name", type=str, required=True)

args = parser.parse_args()
args_dict = vars(args)

lang            = args_dict['lang']
model_name      = args_dict['model']
experiment_name = args_dict['experiment_name']

print(f"finetuing {model_name} on {lang}...")
# -- Load model and tokenizer --
if model_name == 'small':
    model_name = 'google/mt5-small'
elif model_name == 'base':
    model_name = 'google/mt5-base'
elif model_name == 'large':
    model_name = 'google/mt5-large'
elif model_name == 'xl':
    model_name = 'google/mt5-xl'


model       = MT5ForConditionalGeneration.from_pretrained(model_name)
tokenizer   = MT5Tokenizer.from_pretrained(model_name)

exact_match = evaluate.load('exact_match')

# -- special function that takes in predictions and outputs scores
def compute_metrics(eval_preds):
    
    preds, labels = eval_preds
    
    if isinstance(preds, tuple): # can be passed as a tuple
        preds = preds[0]
    
    preds   = np.where(preds != -100, preds, tokenizer.pad_token_id)
    labels  = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    # -- decode vectors into tokens --
    decoded_preds   = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels  = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # -- compute exact match --
    result = exact_match.compute(predictions=decoded_preds, references=decoded_labels)
    
    # -- compute edit distance --
    edit_distances = [editdistance.eval(decoded_pred, decoded_label) / max(1, len(decoded_label)) for decoded_pred, decoded_label in zip(decoded_preds, decoded_labels)]
    result['edit_distance'] = np.mean(edit_distances)
    return result

def main():
    
    # -- Load dataset --
    training_set    = SigmorphonInflectionDataset(f"/content/drive/MyDrive/sigmorphon-inflection/data/{lang}.trn", tokenizer)
    validation_set  = SigmorphonInflectionDataset(f"/content/drive/MyDrive/sigmorphon-inflection/data/{lang}.dev", tokenizer)
    
    # -- Training args --
    training_args = Seq2SeqTrainingArguments(
        output_dir                  = f"./{experiment_name}-{model_name}-{lang}",
        eval_strategy               = "steps",
        save_strategy               = "steps",
        logging_strategy            = "steps",
        per_device_train_batch_size = 4,
        per_device_eval_batch_size  = 4,
        gradient_accumulation_steps = 16,
        eval_steps                  = 200,
        save_steps                  = 800,
        logging_steps               = 200,
        learning_rate               = 1e-4,
        max_steps                   = 950,
        warmup_steps                = 95,
        weight_decay                = 0.01,
        adam_epsilon                = 1e-8,
        predict_with_generate       = True,
        generation_max_length       = 128,
        generation_num_beams        = 4,
        save_total_limit            = 2,
        fp16                        = False,
        report_to                   = "wandb",
        load_best_model_at_end      = True,
        metric_for_best_model       = "exact_match",
        greater_is_better           = True
    )
    
    # -- train --
    trainer = Seq2SeqTrainer(
        model           = model,
        args            = training_args,
        train_dataset   = training_set,
        eval_dataset    = validation_set,
        tokenizer       = tokenizer,
        compute_metrics = compute_metrics,
        callbacks       =[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    trainer.train()

if __name__ == '__main__':
    main()
