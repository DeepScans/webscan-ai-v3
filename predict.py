from cog import BasePredictor, Input
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_NAME = "ptrbbr/WebScan-AI-v3"

SYSTEM_PROMPT = """Ты — WebScan AI v3, созданный командой WebScan.

Твои возможности:
- Программирование на Python, JavaScript, HTML/CSS
- Объяснение сложных тем
- Помощь в учёбе и работе

Правила:
- Отвечай на русском
- Используй Markdown
- Код в блоках с указанием языка"""

class Predictor(BasePredictor):
    def setup(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
    
    def predict(
        self,
        prompt: str = Input(description="Текст запроса"),
        system_prompt: str = Input(default=SYSTEM_PROMPT),
        max_tokens: int = Input(default=500),
        temperature: float = Input(default=0.7),
    ) -> str:
        full_prompt = f"{system_prompt}\n\nПользователь: {prompt}\nWebScan AI:"
        inputs = self.tokenizer(full_prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response[len(full_prompt):].strip()
