from openai import OpenAI
from pathlib import Path
import json
import time

# DeepSeek
client = OpenAI(
    api_key = "sk-c8dc703c92f44898839ed42ab091ec86",
    base_url = "https://api.deepseek.com/v1",
    max_retries=0,
    timeout=90.0
)
MODEL = "deepseek-flash"

SYSTEM_PROMPT = (Path(__file__).parent/"system_prompt.txt").read_text(encoding = "utf-8")

params = {}
if MODEL.lower().startswith("gpt"):
    params["reasoning_effort"] = "none"
elif MODEL.lower().startswith("deepseek"):
    params["extra_body"] = {"thinking": {"type": "disabled"}}
elif MODEL.lower().lower().startswith("qwen"):
    params["extra_body"] = {"enable_thinking": False}
      

def request(image, annotation, prompt):
    start_time = time.perf_counter()
    response = client.chat.completions.create(
        model = MODEL,
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image}"
                        }
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{annotation}"
                        }
                    },
                    {
                         "type": "text",
                         "text": prompt
                    }
                ]
            }
        ],
        temperature = 1,
        **params
    )
    latency = time.perf_counter() - start_time
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens

    answer = response.choices[0].message.content.strip()
    if answer.startswith("```"):
            answer = "\n".join(answer.splitlines()[1:-1]).strip()
    result = json.loads(answer)

    return result, latency, input_tokens, output_tokens