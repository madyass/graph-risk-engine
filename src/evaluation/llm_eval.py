from __future__ import annotations

import json
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.evaluation.metrics import ModelPrediction

SYSTEM_PROMPT = """You are a senior software reliability engineer evaluating a Pull Request diff before deployment.
Analyze the code change for latent semantic bugs, broken invariants, unhandled None/edge cases, or downstream contract violations.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "risk_probability": <float between 0.0 and 1.0>,
  "suspected_nodes": [<list of up to 3 exact node IDs from the context, or empty list if clean>],
  "failure_hypothesis": "<concise technical explanation of what breaks and why, or 'Clean change'>"
}"""


def build_user_prompt(sample: dict[str, Any], use_graph: bool) -> str:
    parts = [f"Repository: {sample['repo']}\n"]
    if use_graph:
        parts.append(
            "### CODE DEPENDENCY & BLAST-RADIUS GRAPH CONTEXT\n"
            f"{sample['graph_tree_context']}\n\n"
        )
    parts.append(
        "### INCOMING PULL REQUEST DIFF\n"
        f"```diff\n{sample['diff_text'][:3500]}\n```\n\n"
        "Output ONLY the JSON object."
    )
    return "".join(parts)


def parse_llm_json(raw_text: str, sample_id: str) -> ModelPrediction:
    # <think>...</think> bloğunu temizle
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return ModelPrediction(sample_id=sample_id, risk_prob=0.5, suspected_nodes=[], failure_hypothesis="parse_error")

    try:
        data = json.loads(match.group(0))
        prob = float(data.get("risk_probability", 0.5))
        prob = max(0.0, min(1.0, prob))
        nodes = data.get("suspected_nodes", [])
        if not isinstance(nodes, list):
            nodes = []
        nodes = [str(n).strip() for n in nodes[:3]]
        hyp = str(data.get("failure_hypothesis", ""))
        return ModelPrediction(sample_id=sample_id, risk_prob=prob, suspected_nodes=nodes, failure_hypothesis=hyp)
    except Exception:
        return ModelPrediction(sample_id=sample_id, risk_prob=0.5, suspected_nodes=[], failure_hypothesis="json_error")


class QwenRiskEvaluator:
    def __init__(self, model_id: str = "Qwen/Qwen3-8B") -> None:
        print(f"Model yükleniyor (4-bit): {model_id}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self.model.eval()

    @torch.inference_mode()
    def predict_dataset(
        self,
        samples: list[dict[str, Any]],
        use_graph: bool,
        max_new_tokens: int = 512,
    ) -> dict[str, ModelPrediction]:
        preds: dict[str, ModelPrediction] = {}
        mode_tag = "Graph+Diff" if use_graph else "Diff-Only"

        for idx, sample in enumerate(samples, 1):
            sid = sample["sample_id"]
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(sample, use_graph=use_graph)},
            ]
            # Qwen3'te hızlı/deterministik değerlendirme için enable_thinking=False veya kısa bütçe
            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=6144).to(self.model.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
            raw_out = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            preds[sid] = parse_llm_json(raw_out, sid)

            if idx % 10 == 0 or idx == len(samples):
                print(f"[{mode_tag}] {idx}/{len(samples)} tamamlandı...")

        return preds
