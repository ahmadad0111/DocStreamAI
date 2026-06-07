class RAGChain:

    def __init__(self, embedder, vector_store, llm):
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm

    def retrieve(self, query, top_k=5):

        query_vec = self.embedder.model.encode(query).tolist()

        results = self.vector_store.search(query_vec, top_k=top_k)

        return results



    def build_prompt(self, query, chunks):

        context_blocks = []

        for i, chunk in enumerate(chunks):
            context_blocks.append(
                f"[Source {i+1} | Page {chunk.payload.get('page')}]\n"
                f"{chunk.payload['text']}"
            )

        context = "\n\n".join(context_blocks)

        prompt = f"""
            You are a precise RAG-based assistant.

            Rules:
            - Answer ONLY using provided context
            - If not in context, say "Not found in document"
            - Do NOT paraphrase outside context
            - Do NOT copy full sentences from context
            - Keep answer 5–7 lines max
            - Summarize in your own words
            - Always cite sources [Source X]

            Context:
            {context}

            Question:
            {query}

            Answer:
            """

        return prompt

    # def generate(self, query):

    #     chunks = self.retrieve(query)

    #     prompt = self.build_prompt(query, chunks)

    #     response = self.llm(prompt)

    #     return response, chunks

    def generate(self, query):

        # 1. Retrieve
        chunks = self.retrieve(query)

        # 2. FILTER low-quality chunks (IMPORTANT)
        filtered = []
        for c in chunks:
            score = getattr(c, "score", None)

            # fallback safety if score not available
            if score is None or score >= 0.78:
                filtered.append(c)

        chunks = filtered[:5]  # keep top 5 only

        # 3. DEDUPLICATE chunks (VERY IMPORTANT)
        seen = set()
        unique_chunks = []

        for c in chunks:
            text = c.payload["text"]

            if text not in seen:
                unique_chunks.append(c)
                seen.add(text)

        chunks = unique_chunks

        # 4. Build prompt
        prompt = self.build_prompt(query, chunks)

        # 5. Generate response
        response = self.llm(prompt)

        # 6. Return structured output (production style)
        return {
            "answer": response,
            "sources": [
                {
                    "page": c.payload.get("page"),
                    "text": c.payload["text"][:120]
                }
                for c in chunks
            ]
        }