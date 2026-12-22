"""Minimal Gemini client over plain HTTPS. No SDK, so nothing extra to install."""
import json
import re
import urllib.error
import urllib.request

BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-flash-latest"


class LLMError(RuntimeError):
    pass


def _request(url, api_key, payload=None, timeout=45):
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        try:
            detail = json.loads(err.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception:
            detail = ""
        raise LLMError(f"Gemini API error {err.code}. {detail}".strip()) from None
    except (urllib.error.URLError, TimeoutError) as err:
        raise LLMError(f"Could not reach the Gemini API ({err}).") from None


def list_flash_models(api_key):
    """Names of Flash models that support generateContent, newest first."""
    if not api_key:
        raise LLMError("No API key set.")
    data = _request(f"{BASE}/models?pageSize=200", api_key)
    names = []
    for m in data.get("models", []):
        name = m.get("name", "").replace("models/", "")
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" not in methods or "flash" not in name:
            continue
        if re.search(r"lite|preview|exp|image|tts|live|audio|thinking|embed|vision", name):
            continue
        names.append(name)

    def version(n):
        found = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return float(found.group(1)) if found else 0.0

    return sorted(set(names), key=lambda n: (version(n), -len(n)), reverse=True)


def generate(api_key, model, system, prompt, temperature=0.2, max_tokens=900):
    if not api_key:
        raise LLMError("No API key set.")
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    data = _request(f"{BASE}/models/{model}:generateContent", api_key, payload)
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError):
        reason = data.get("promptFeedback", {}).get("blockReason", "empty response")
        raise LLMError(f"The model returned no answer ({reason}).") from None
    if not text:
        raise LLMError("The model returned an empty answer.")
    return text
