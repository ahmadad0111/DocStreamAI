class DummyLLM:

    def __call__(self, prompt):
        return "LLM RESPONSE PLACEHOLDER (we will connect real model next)"

from openai import OpenAI


class OpenAILLM:

    def __init__(self, api_key, model="gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def __call__(self, prompt):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that answers using provided context only."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content


import requests


class LocalLLM:

    def __init__(self, model="llama3"):
        self.model = model

    def __call__(self, prompt):

        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False
                }
            )

            result = response.json()

            # DEBUG SAFETY (VERY IMPORTANT)
            if "response" in result:
                return result["response"]

            elif "error" in result:
                return f"[OLLAMA ERROR] {result['error']}"

            else:
                return f"[UNEXPECTED RESPONSE] {result}"

        except Exception as e:
            return f"[REQUEST FAILED] {str(e)}"