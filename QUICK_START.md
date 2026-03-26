# Quick Start Guide - MCQ Fine-tuning

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies
```powershell
python -m venv mcq_env
.\mcq_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Start Fine-tuning
```powershell
python fine_tune_mcq_model.py
```

The script will:
- ✅ Load all 4 MCQ JSON files (40,000 MCQs total)
- ✅ Process and format the data
- ✅ Fine-tune GPT-2 model (~30 min on CPU, ~5 min on GPU)
- ✅ Save to `mcq_fine_tuned_model/`
- ✅ Generate sample MCQs

### Step 3: Generate New MCQs
```powershell
python generate_mcq.py
```

## 📊 What's Happening

**fine_tune_mcq_model.py:**
- Loads MCQs from JSON files
- Formats each MCQ: Subject | Topic | Question | Options | Answer | Explanation
- Splits into 90% training, 10% validation
- Trains GPT-2 with Adam optimizer
- Saves best model checkpoints

**generate_mcq.py:**
- Loads the fine-tuned model
- Takes subject/topic/difficulty as input
- Generates realistic MCQs
- Saves results to JSON

## ⚙️ Adjust Settings

Edit `fine_tune_mcq_model.py` to customize:

```python
MODEL_NAME = "distilgpt2"  # Faster, less accurate
MODEL_NAME = "gpt2"         # Balanced (default)
MODEL_NAME = "gpt2-medium"  # Slower, more accurate

BATCH_SIZE = 8              # Reduce if running out of memory
EPOCHS = 3                  # More epochs = better quality but slower
LEARNING_RATE = 5e-5        # Default is good for most cases
```

## 💡 Tips

- **First time?** Use defaults, just run the scripts
- **Low memory?** Use `distilgpt2` or reduce `BATCH_SIZE = 4`
- **Have GPU?** Training is 5-10x faster
- **Want better quality?** Increase `EPOCHS` to 5-10

## ✅ Expected Output

```
Loading english_mcqs_10000_open_safe.json...
Loading general_knowledge_mcqs_10000_open_safe.json...
Loading quantitative_aptitude_mcqs_10000_open_safe.json...
Loading reasoning_mcqs_10000_open_safe.json...
Total MCQs loaded: 40000

Starting fine-tuning...
Epoch 1/3: 100%|████████| 5000/5000 [25:43<00:00]
Epoch 2/3: 100%|████████| 5000/5000 [25:42<00:00]  
Epoch 3/3: 100%|████████| 5000/5000 [25:50<00:00]

Saving fine-tuned model to ./mcq_fine_tuned_model

Fine-tuning complete!
```

## 🎯 What You Get

- `mcq_fine_tuned_model/` - Ready-to-use fine-tuned model
- `generated_mcqs.json` - Sample generated MCQs
- `logs/` - Training metrics (loss, etc.)

## 📚 Next Steps

1. **Experiment** with different models and parameters
2. **Evaluate** generated MCQ quality
3. **Deploy** the model to your application
4. **Fine-tune** further with domain-specific data

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| "CUDA out of memory" | Set `BATCH_SIZE = 4` or use `distilgpt2` |
| "Takes too long" | Use GPU or reduce `MAX_SEQ_LENGTH = 256` |
| "ModuleNotFoundError" | Run `pip install -r requirements.txt` again |

Good luck! 🎓
