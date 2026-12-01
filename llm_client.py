import json
from urllib.request import Request, urlopen


class OllamaClient:
    def __init__(self, model="qwen2.5:1.5b"):
        self.model = model
        self.endpoint = "http://127.0.0.1:11434/api/generate"

    def generate(self, prompt):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1
            }
        }

        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urlopen(request, timeout=180) as response:
            return json.loads(response.read())["response"]
