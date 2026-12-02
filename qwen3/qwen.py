import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, StoppingCriteria

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DEVICE = "mps"
MAX_NEW_TOKENS = 256
STOP = "\n\nScene:"  # the model has finished its answer and started writing a new example
END_OF_TEXT_MARKERS = ["<|endoftext|>", "<|im_end|>"]

tokenizer = model = generation_config = None


def load():
    global tokenizer, model, generation_config
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(DEVICE).eval()
    # Greedy decoding. A fresh config, because Qwen3's default generation config samples.
    generation_config = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)


class StopAtText(StoppingCriteria):
    """Stops generation once the new text contains STOP (which spans several tokens)."""

    def __init__(self, prompt_length):
        self.prompt_length = prompt_length

    def __call__(self, token_ids, scores, **kwargs):
        new_text = tokenizer.decode(token_ids[0, self.prompt_length:], skip_special_tokens=False)
        return STOP in new_text


@torch.inference_mode()
def generate(prompt):
    """The model's greedy continuation of the prompt."""
    if model is None:
        load()
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    prompt_length = prompt_ids.shape[1]
    output_ids = model.generate(prompt_ids, generation_config=generation_config,
                                stopping_criteria=[StopAtText(prompt_length)],
                                attention_mask=torch.ones_like(prompt_ids))
    response = tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=False)
    response = response.split(STOP)[0]
    for marker in [tokenizer.eos_token, *END_OF_TEXT_MARKERS]:
        response = response.removesuffix(marker)
    return response
