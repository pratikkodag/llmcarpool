import pytest
import torch

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="session")
def loaded():
    from transformers import AutoTokenizer

    from llmcarpool.model import load_model

    torch.manual_seed(0)
    model, model_dir = load_model(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer, model_dir
