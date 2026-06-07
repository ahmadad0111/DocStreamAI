class RAGService:

    def __init__(self, rag_chain):
        self.rag_chain = rag_chain

    def query(self, question: str):
        return self.rag_chain.generate(question)

    def stream(self, question: str):
        return self.rag_chain.stream(question)