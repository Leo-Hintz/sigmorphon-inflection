from transformers import MT5ForConditionalGeneration, MT5Tokenizer, MT5Config, Seq2SeqTrainingArguments, Seq2SeqTrainer
from dataset import SigmorphonInflectionDataset

def main():
    # -- Load model and tokenizer --

    model = MT5ForConditionalGeneration.from_pretrained("google/mt5-small")
    tokenizer = MT5Tokenizer.from_pretrained("google/mt5-small")

    # -- Load dataset --
    training_set = SigmorphonInflectionDataset("../data/eng.trn", tokenizer)
    validation_set = SigmorphonInflectionDataset("../data/eng.dev", tokenizer)

    # -- print dataset --
        
    # -- training args --
    training_args = Seq2SeqTrainingArguments(
        output_dir="./mt5-finetuned",
        eval_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        per_device_train_batch_size=4,          # tune based on GPU RAM
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=16,         # use to simulate larger batch
        eval_steps=1000,
        save_steps=1000,
        logging_steps=200,
        learning_rate=3e-4,
        num_train_epochs=10,
        warmup_steps=500,
        weight_decay=0.01,
        predict_with_generate=True,             # important for encoder-decoder models
        generation_max_length=128,
        generation_num_beams=4,
        save_total_limit=2,
        fp16=False,                              # use if training with GPU that supports FP16
        report_to="wandb",
        load_best_model_at_end=True,
        metric_for_best_model="exact_match",    # customize based on your metric
        greater_is_better=True
    )
    
    # -- train --
    trainer = Seq2SeqTrainer(
        model           = model,
        args            = training_args,
        train_dataset   = training_set,
        eval_dataset    = validation_set,
        tokenizer       = tokenizer,
    )
    trainer.train()
    trainer.save_model('./models/mt5-model')
    tokenizer.save_pretrained('./tokenizers/mt5-tokenizer')
if __name__ == '__main__':
    main()