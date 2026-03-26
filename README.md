# MCQ Generation Model Fine-tuning

Fine-tune a language model (GPT-2 by default) on your MCQ dataset to generate new MCQs across different subjects and topics.

## Overview

This project provides:
- **fine_tune_mcq_model.py**: Complete fine-tuning pipeline
- **generate_mcq.py**: Inference script to generate new MCQs
- **requirements.txt**: All dependencies

## Prerequisites

- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)
- 8GB+ RAM (or GPU with 4GB+ VRAM)

## Installation

### 1. Create a Virtual Environment (Recommended)

**Windows:**
```powershell
python -m venv mcq_env
.\mcq_env\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
python -m venv mcq_env
source mcq_env/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) GPU Support

For faster training on NVIDIA GPUs:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### Step 1: Fine-tune the Model

```bash
python fine_tune_mcq_model.py
```

This will:
- Load all MCQ JSON files from the directory
- Preprocess the data into training format
- Fine-tune GPT-2 for ~3 epochs (adjustable)
- Save the model to `mcq_fine_tuned_model/`
- Display sample generation

**Configuration options** (edit in `fine_tune_mcq_model.py`):
```python
MODEL_NAME = "gpt2"              # Model size: gpt2, gpt2-medium, distilgpt2
OUTPUT_DIR = "./mcq_fine_tuned_model"
BATCH_SIZE = 8                   # Reduce if GPU memory issues
EPOCHS = 3                        # More epochs = better but slower
LEARNING_RATE = 5e-5
MAX_SEQ_LENGTH = 512
```

### Step 2: Generate New MCQs

```bash
python generate_mcq.py
```

This will:
- Load the fine-tuned model
- Generate MCQs for sample configurations
- Save results to `generated_mcqs.json`

**Custom generation** (edit `configs` in `generate_mcq.py`):
```python
configs = [
    {"subject": "mathematics", "topic": "algebra", "difficulty": "medium"},
    {"subject": "english", "topic": "vocabulary", "difficulty": "easy"},
    # Add more configurations...
]
```

## Data Format

The fine-tuning script expects MCQ JSON files with this structure:

```json
{
    "id": "eng-00001",
    "subject": "english",
    "topic": "synonyms",
    "difficulty": "easy",
    "question": "Choose the synonym of 'rapid'.",
    "options": ["swift", "slow", "opposite", "unrelated"],
    "correct_option": "A",
    "explanation": "'swift' is the closest synonym...",
    "exam": "competitive_exam"
}
```

The script automatically formats these into training text.

## Advanced Usage

### Custom Model

Change the model in `fine_tune_mcq_model.py`:
```python
# Smaller, faster:
MODEL_NAME = "distilgpt2"

# Larger, better quality (slower):
MODEL_NAME = "gpt2-medium"

# Using Hugging Face Hub:
MODEL_NAME = "meta-llama/Llama-2-7b-hf"  # Requires huggingface_hub login
```

### Adjust Training Parameters

```python
BATCH_SIZE = 4          # Lower for memory constrained
EPOCHS = 5              # More epochs for better quality
LEARNING_RATE = 1e-4    # Try different learning rates
MAX_SEQ_LENGTH = 256    # Shorter sequences = faster training
```

### Monitor Training

Training logs are saved to `./logs/`. View with TensorBoard:
```bash
tensorboard --logdir ./logs/
```

## Performance Tips

| Issue | Solution |
|-------|----------|
| **Out of Memory** | Reduce BATCH_SIZE, use smaller model (distilgpt2) |
| **Slow Training** | Use GPU, reduce MAX_SEQ_LENGTH, reduce EPOCHS |
| **Poor Generation Quality** | Increase EPOCHS, use larger model, more data |

## Output Files

After fine-tuning:
- `mcq_fine_tuned_model/` - Fine-tuned model weights and tokenizer
- `logs/` - Training logs
- `generated_mcqs.json` - Sample generated MCQs

## Example Output

```
Subject: mathematics
Topic: algebra
Difficulty: medium
Question: Solve for x in 3x + 5 = 20
Options:
A) 5
B) 15/3
C) 10
D) 8
Correct Answer: A
Explanation: Subtracting 5 from both sides gives 3x = 15, so x = 5
```

## Troubleshooting

### "CUDA out of memory"
```bash
# Reduce batch size in fine_tune_mcq_model.py
BATCH_SIZE = 4
```

### "ModuleNotFoundError: transformers"
```bash
pip install transformers --upgrade
```

### "No MCQ files found"
- Ensure JSON files are in same directory as scripts
- Files should match pattern `*_mcqs_*.json`

### Poor Quality Generations
- Train for more epochs: `EPOCHS = 5`
- Use larger model: `MODEL_NAME = "gpt2-medium"`
- Ensure sufficient training data

## Model Comparison

| Model | Speed | Quality | Memory | Best For |
|-------|-------|---------|--------|----------|
| distilgpt2 | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | Fast prototyping |
| gpt2 | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ | Balanced |
| gpt2-medium | ⭐ | ⭐⭐⭐⭐ | ⭐ | Best quality |

## License

This project uses MCQ data. Ensure your datasets comply with licensing requirements.

## Next Steps

1. Run `fine_tune_mcq_model.py` to start training
2. Monitor progress in terminal output
3. Once complete, run `generate_mcq.py` for inference
4. Adjust hyperparameters based on results
5. Deploy the model for your use case

---

For issues or questions, check the troubleshooting section or experiment with different hyperparameters!
