"""
MCQ Generation Fine-tuning Script
Fine-tunes a language model on MCQ data using Hugging Face Transformers
"""

import json
import os
from pathlib import Path
from typing import List, Dict
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TextDataCollatorForLanguageModeling,
    Trainer, 
    TrainingArguments
)

# Configuration
MODEL_NAME = "gpt2"  # Change to "gpt2-medium", "distilgpt2", or other models
OUTPUT_DIR = "./mcq_fine_tuned_model"
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 5e-5
MAX_SEQ_LENGTH = 512

class MCQDataProcessor:
    """Process MCQ JSON files into training format"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.mcqs = []
    
    def load_mcq_files(self) -> None:
        """Load all MCQ JSON files from the directory"""
        json_files = list(self.data_dir.glob("*_mcqs_*.json"))
        
        for file_path in json_files:
            print(f"Loading {file_path.name}...")
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.mcqs.extend(data)
        
        print(f"Total MCQs loaded: {len(self.mcqs)}")
    
    def format_mcq(self, mcq: Dict) -> str:
        """Format single MCQ into text for fine-tuning"""
        # Format: Subject | Topic | Question | Options | Correct Answer | Explanation
        
        subject = mcq.get('subject', 'general')
        topic = mcq.get('topic', '')
        question = mcq.get('question', '')
        options = mcq.get('options', [])
        correct_option = mcq.get('correct_option', '')
        explanation = mcq.get('explanation', '')
        difficulty = mcq.get('difficulty', '')
        
        # Create option text (A, B, C, D)
        option_text = ""
        for i, opt in enumerate(options):
            option_text += f"{chr(65 + i)}) {opt} "
        
        # Format as structured text
        formatted = f"""Subject: {subject}
Topic: {topic}
Difficulty: {difficulty}
Question: {question}
Options:
{option_text}
Correct Answer: {correct_option}
Explanation: {explanation}

"""
        return formatted
    
    def create_training_dataset(self) -> List[str]:
        """Convert MCQs to training texts"""
        training_texts = []
        for mcq in self.mcqs:
            formatted_text = self.format_mcq(mcq)
            training_texts.append(formatted_text)
        
        return training_texts

class MCQFineTuner:
    """Fine-tune model on MCQ data"""
    
    def __init__(self, model_name: str, output_dir: str):
        self.model_name = model_name
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load tokenizer and model
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def prepare_dataset(self, texts: List[str]) -> Dataset:
        """Tokenize and prepare dataset for training"""
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                padding="max_length",
                return_tensors="pt"
            )
        
        # Create dataset
        dataset = Dataset.from_dict({"text": texts})
        
        # Tokenize
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"]
        )
        
        return tokenized_dataset
    
    def fine_tune(self, training_texts: List[str]) -> None:
        """Execute fine-tuning"""
        
        print("Preparing dataset...")
        train_dataset = self.prepare_dataset(training_texts)
        
        # Split into train/eval (90/10 split)
        split_dataset = train_dataset.train_test_split(test_size=0.1)
        train_dataset = split_dataset["train"]
        eval_dataset = split_dataset["test"]
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Evaluation samples: {len(eval_dataset)}")
        
        # Data collator
        data_collator = TextDataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            save_steps=500,
            save_total_limit=2,
            eval_steps=500,
            evaluation_strategy="steps",
            learning_rate=LEARNING_RATE,
            weight_decay=0.01,
            warmup_steps=100,
            logging_steps=100,
            logging_dir="./logs",
            fp16=torch.cuda.is_available(),
            dataloader_pin_memory=True
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator
        )
        
        # Train
        print("Starting fine-tuning...")
        trainer.train()
        
        # Save fine-tuned model
        print(f"Saving fine-tuned model to {self.output_dir}")
        self.model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        
        print("Fine-tuning complete!")
    
    def generate_mcq(self, prompt: str, max_length: int = 200) -> str:
        """Generate MCQ using fine-tuned model"""
        
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                num_beams=5,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text

def main():
    """Main execution"""
    
    # Get current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load and process MCQ data
    print("=" * 50)
    print("MCQ Fine-tuning Pipeline")
    print("=" * 50)
    
    processor = MCQDataProcessor(current_dir)
    processor.load_mcq_files()
    
    training_texts = processor.create_training_dataset()
    
    # Fine-tune model
    finetuner = MCQFineTuner(MODEL_NAME, OUTPUT_DIR)
    finetuner.fine_tune(training_texts)
    
    # Example generation
    print("\n" + "=" * 50)
    print("Generating Sample MCQ")
    print("=" * 50)
    
    prompt = "Subject: mathematics\nTopic: algebra\nDifficulty: medium\nQuestion: Solve for x in"
    generated_mcq = finetuner.generate_mcq(prompt)
    
    print(f"Prompt: {prompt}")
    print(f"\nGenerated MCQ:\n{generated_mcq}")

if __name__ == "__main__":
    main()
