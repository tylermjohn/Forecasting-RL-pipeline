"""
Llama-based forecaster implementation.
Works with any Llama model (1B, 3B, 8B, etc.)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List
from .base import BaseForecaster, ForecastPrediction, extract_probability


class LlamaForecaster(BaseForecaster):
    """
    Forecaster using Llama models.
    Model-agnostic: works with any size (1B to 70B+).
    """

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.2-3B",
        device: str = "auto",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        **kwargs
    ):
        """
        Initialize Llama forecaster.

        Args:
            model_name: HuggingFace model identifier
            device: Device to use ("cuda", "cpu", or "auto")
            load_in_8bit: Use 8-bit quantization (saves memory)
            load_in_4bit: Use 4-bit quantization (saves more memory)
        """
        super().__init__(model_name, **kwargs)

        self.device = device
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        model_kwargs = {}
        if load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        elif load_in_4bit:
            model_kwargs["load_in_4bit"] = True
        else:
            model_kwargs["device_map"] = device

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            **model_kwargs
        )

        if not (load_in_8bit or load_in_4bit):
            self.model.eval()

    def _create_prompt(self, question: str, context: str = "") -> str:
        """
        Create a forecasting prompt.
        This is where you can customize the reasoning style.
        """
        prompt = f"""You are an expert forecaster. Your task is to estimate the probability that the following event will occur.

Question: {question}

"""
        if context:
            prompt += f"""Context:
{context}

"""

        prompt += """Please provide your forecast as a probability between 0% and 100%.

Think step by step:
1. Consider the base rate for this type of event
2. Evaluate any specific evidence or information
3. Consider potential biases in your reasoning
4. Adjust your estimate accordingly

Your forecast (as a percentage): """

        return prompt

    def predict(
        self,
        question: str,
        context: str = "",
        temperature: float = 0.7,
        max_new_tokens: int = 256,
        **kwargs
    ) -> ForecastPrediction:
        """
        Generate a single forecast.
        """
        prompt = self._create_prompt(question, context)

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )

        if not (self.load_in_8bit or self.load_in_4bit):
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs
            )

        # Decode
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        # Extract probability
        probability = extract_probability(response)

        return ForecastPrediction(
            question_id="",  # Will be set by caller
            probability=probability,
            reasoning=response.strip(),
        )

    def batch_predict(
        self,
        questions: List[tuple[str, str]],
        **kwargs
    ) -> List[ForecastPrediction]:
        """
        Generate forecasts for multiple questions.
        Uses batching for efficiency.
        """
        # For simplicity, process sequentially
        # Can be optimized with actual batching
        predictions = []
        for question, context in questions:
            pred = self.predict(question, context, **kwargs)
            predictions.append(pred)

        return predictions

    def update_with_feedback(
        self,
        predictions: List[ForecastPrediction],
        outcomes: List[bool],
        rewards: List[float]
    ):
        """
        Placeholder for RL update.
        Will be implemented with TRL in the training module.
        """
        # This will be handled by the RL training loop
        # The model itself doesn't need to implement this
        pass

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        self.model = AutoModelForCausalLM.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
