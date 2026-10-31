import requests


def build_prompt(question, contexts):
    ctx = "\n\n".join(
        f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(contexts, 1)
    )
    return f"""You are a careful study assistant. Answer ONLY using the context below.
If the answer is not in the context, reply exactly: I couldn't find this in your documents.
Explain simply and cite sources like [1], [2].

Context:
{ctx}

Question: {question}
Answer:"""


def ask_ollama(prompt, model="llama3.2", host="http://localhost:11434"):
    r = requests.post(
        f"{host}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"temperature": 0.1}},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["response"]
