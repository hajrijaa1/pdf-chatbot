import os
import requests

LM_STUDIO_URL = os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234")
# LM Studio koristi model koji je trenutno učitan; stvarni naziv se
# bilježi iz odgovora servera (polje "model").
LM_MODEL_NAME = "local-model"


def list_models():
    """Vraća listu modela koje LM Studio server prijavljuje, ili None ako server nije dostupan."""
    try:
        r = requests.get(LM_STUDIO_URL.rstrip("/") + "/v1/models", timeout=10)
        r.raise_for_status()
        return [m.get("id", "?") for m in r.json().get("data", [])]
    except Exception:
        return None


def generate_full(prompt: str, max_tokens: int = 300, temperature: float = 0.0) -> dict:
    """
    Vraća rječnik:
      text, model, prompt_tokens, completion_tokens, finish_reason, error
    finish_reason: "stop" (model sam završio) ili "length" (presječeno zbog max_tokens)
    """
    url = LM_STUDIO_URL.rstrip("/") + "/v1/chat/completions"

    payload = {
        "model": LM_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    out = {"text": "", "model": "", "prompt_tokens": None, "completion_tokens": None,
           "finish_reason": "", "error": ""}

    try:
        r = requests.post(url, json=payload, timeout=300)
        r.raise_for_status()
        data = r.json()

        out["model"] = data.get("model", "")
        usage = data.get("usage") or {}
        out["prompt_tokens"] = usage.get("prompt_tokens")
        out["completion_tokens"] = usage.get("completion_tokens")

        if data.get("choices"):
            choice = data["choices"][0]
            out["finish_reason"] = choice.get("finish_reason", "")
            content = (choice.get("message") or {}).get("content")
            out["text"] = content.strip() if content else "[LLM] Prazan odgovor."
        else:
            out["text"] = "[LLM] Neočekivan odgovor od modela."

    except requests.exceptions.Timeout:
        out["text"] = "[LLM ERROR] Timeout."
        out["error"] = "timeout"
    except requests.exceptions.ConnectionError:
        out["text"] = "[LLM ERROR] LM Studio nije pokrenut."
        out["error"] = "connection"
    except Exception as e:
        out["text"] = f"[LLM ERROR] {e}"
        out["error"] = str(e)

    return out


def generate(prompt: str, max_tokens: int = 300, temperature: float = 0.0) -> str:
    """Stari interfejs (samo tekst) - ostavljen radi kompatibilnosti."""
    return generate_full(prompt, max_tokens, temperature)["text"]
