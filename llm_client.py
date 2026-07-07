import os
import requests

LM_STUDIO_URL = os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234")
LM_MODEL_NAME = "local-model"

def generate(prompt: str, max_tokens: int = 300, temperature: float = 0.0) -> str:

    url = LM_STUDIO_URL.rstrip("/") + "/v1/chat/completions"

    payload = {
        "model": LM_MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature
    }

    try:
        r = requests.post(url, json=payload, timeout=300)
        r.raise_for_status()
        data = r.json()

        if "choices" in data and data["choices"]:
            content = data["choices"][0]["message"]["content"]
            return content.strip() if content else "[LLM] Prazan odgovor."

        return "[LLM] Neočekivan odgovor od modela."

    except requests.exceptions.Timeout:
        return "[LLM ERROR] Timeout."

    except requests.exceptions.ConnectionError:
        return "[LLM ERROR] LM Studio nije pokrenut."

    except Exception as e:
        return f"[LLM ERROR] {e}"