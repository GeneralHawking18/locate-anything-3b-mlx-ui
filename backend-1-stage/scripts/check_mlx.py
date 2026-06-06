"""Standalone smoke test: loads MLX model from artifacts/local_model/ and runs one inference."""
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_PATH = "./artifacts/local_model"
TEST_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
TEST_PROMPT = "Locate all the instances that matches the following description: cat."

print("Loading model from artifacts/local_model/...")
model, processor = load(MODEL_PATH)
config = load_config(MODEL_PATH)
print("Model loaded.")

formatted_prompt = apply_chat_template(
    processor, config, TEST_PROMPT, num_images=1
)

print("Running inference...")
output = generate(
    model,
    processor,
    formatted_prompt,
    [TEST_IMAGE_URL],
    max_tokens=512,
    temp=0.0,
)

raw_text = output.text if hasattr(output, "text") else output
print("Raw output:", raw_text)
assert "<box>" in raw_text, f"Expected <box> token in output, got: {raw_text}"
print("PASS: bounding box token found in output.")
