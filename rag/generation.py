
from groq import Groq

from .config import (
    GROQ_API_KEY,
    GROQ_MODEL
)

def generate_answer(
    question: str,
    retrieved_chunks
):

    if not GROQ_API_KEY:

        raise RuntimeError(
            "GROQ_API_KEY is missing. "
            "Add it to your .env file."
        )

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the indexed sources."
        )

    # Prepare retrieved context
    context_parts = []

    for index, item in enumerate(
        retrieved_chunks,
        start=1
    ):

        if item["source_type"] == "pdf":

            location = (
                f"PDF: {item['source']}, "
                f"page {item['page']}"
            )

        else:

            location = (
                f"Webpage: {item['source']}"
            )

        context_parts.append(

            f"[S{index}] {location}\n"
            f"{item['text']}"

        )

    context = "\n\n".join(
        context_parts
    )

    # System prompt
    system_prompt = """
You are a careful document question-answering assistant.

Follow these rules:

1. Answer using only the supplied context.
2. Do not invent facts or information.
3. If the answer is not available in the context,
   clearly say that you cannot find it.
4. Cite factual claims using source references
   such as [S1], [S2], etc.
5. If multiple sources disagree, explain the
   disagreement and cite both sources.
6. Give clear and simple explanations.
"""

    user_prompt = f"""
CONTEXT:

{context}

QUESTION:

{question}

Provide a clear and accurate answer
with source citations.
"""

    # Connect to Groq
    client = Groq(
        api_key=GROQ_API_KEY
    )

    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": user_prompt
            }

        ],

        temperature=0.2,

        max_tokens=1000

    )

    answer = (
        response.choices[0].message.content
    )

    return answer or "The model returned an empty response."