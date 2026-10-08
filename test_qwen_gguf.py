from llama_cpp import Llama

MODEL_PATH = r"C:\Users\Admin\.cache\huggingface\hub\models--Qwen--Qwen3-8B-GGUF\snapshots\7c41481f57cb95916b40956ab2f0b139b296d974\Qwen3-8B-Q4_K_M.gguf"

print("Loading model...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=8,
    n_gpu_layers=0,
    verbose=False,
)

print("Model loaded.")
print("Generating...")

response = llm.create_chat_completion(
    messages=[
        {
            "role": "system",
            "content": (
                "You are a classification assistant. "
                "Do not think or explain. "
                "Return only valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                "/no_think\n"
                "Classify this headline as sarcastic or non-sarcastic.\n\n"
                "Headline: Trolling SRK because his cousin is contesting "
                "elections in Pakistan is reprehensible"
            ),
        },
    ],
    max_tokens=100,
    temperature=0.0,
    response_format={"type": "json_object"},
)

print("\nMODEL RESPONSE:")
print(response["choices"][0]["message"]["content"])