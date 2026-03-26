"""
MCQ Generation Script
Use fine-tuned model to generate new MCQs
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from datetime import datetime

class MCQGenerator:
    """Generate MCQs using fine-tuned model"""
    
    def __init__(self, model_path: str = "./mcq_fine_tuned_model"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        print(f"Loading model from {model_path}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path).to(self.device)
        self.model.eval()
    
    def generate(self, subject: str, topic: str, difficulty: str = "medium", 
                 num_generations: int = 1, max_length: int = 300) -> list:
        """
        Generate new MCQs based on parameters
        
        Args:
            subject: Subject (e.g., 'mathematics', 'english', 'general_knowledge')
            topic: Topic within subject (e.g., 'algebra', 'synonyms')
            difficulty: Difficulty level ('easy', 'medium', 'hard')
            num_generations: Number of MCQs to generate
            max_length: Maximum length of generated text
        
        Returns:
            List of generated MCQ texts
        """
        
        prompt = f"""Subject: {subject}
Topic: {topic}
Difficulty: {difficulty}
Question:"""
        
        generated_mcqs = []
        
        for _ in range(num_generations):
            inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=max_length,
                    num_beams=5,
                    temperature=0.8,
                    top_p=0.95,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.2
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_mcqs.append(generated_text)
        
        return generated_mcqs
    
    def generate_batch(self, configs: list) -> dict:
        """
        Generate MCQs for multiple configurations
        
        Args:
            configs: List of dicts with 'subject', 'topic', 'difficulty'
        
        Returns:
            Dict with generated MCQs
        """
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "generated_mcqs": []
        }
        
        for config in configs:
            subject = config.get('subject', 'general')
            topic = config.get('topic', '')
            difficulty = config.get('difficulty', 'medium')
            
            print(f"Generating for {subject} - {topic} ({difficulty})...")
            
            generated = self.generate(
                subject=subject,
                topic=topic,
                difficulty=difficulty,
                num_generations=1
            )
            
            results["generated_mcqs"].append({
                "config": config,
                "generated_mcq": generated[0]
            })
        
        return results

def main():
    """Generate sample MCQs"""
    
    generator = MCQGenerator()
    
    # Configuration for generation
    configs = [
        {"subject": "mathematics", "topic": "algebra", "difficulty": "medium"},
        {"subject": "english", "topic": "synonyms", "difficulty": "easy"},
        {"subject": "general_knowledge", "topic": "history", "difficulty": "hard"},
    ]
    
    print("\n" + "=" * 60)
    print("MCQ Generation using Fine-tuned Model")
    print("=" * 60)
    
    # Generate batch
    results = generator.generate_batch(configs)
    
    # Display results
    for item in results["generated_mcqs"]:
        print("\n" + "-" * 60)
        print(f"Config: {item['config']}")
        print("-" * 60)
        print(item["generated_mcq"])
    
    # Save results
    output_file = "generated_mcqs.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n\nResults saved to {output_file}")

if __name__ == "__main__":
    main()
