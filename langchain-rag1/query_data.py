import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
You are a precise assistant.
Use ONLY the context below to answer.

If the answer is not present, reply:
"Not found in provided documents."

Context:
{context}

---

Question: {question}
"""


def query_rag(question: str):
    embedding_function = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={'normalize_embeddings': True},
    )

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_function
    )

    results = db.similarity_search_with_relevance_scores(question, k=5)

    if len(results) == 0 or results[0][1] < 0.6:
        print("⚠️ No relevant context found.")
        return

    context_text = "\n\n---\n\n".join([
        doc.page_content for doc, _ in results
    ])

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=question)

    model = ChatOllama(model="mistral-nemo")

    response = model.invoke(prompt)

    sources = [doc.metadata.get("source", None) for doc, _ in results]

    print("\n🧠 Answer:\n", response)
    print("\n📚 Sources:", sources)


def main():
    question = input("❓ Enter your question: ")
    query_rag(question)


if __name__ == "__main__":
    main()
