import streamlit as st

from rag.config import TOP_K, CHUNKS_FILE

from rag.retrieval import retrieve

from rag.generation import generate_answer

# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(

    page_title="Intelligent Document Assistant",

    page_icon="📚",

    layout="wide"

)

st.title("📚 Intelligent Document Assistant")

st.caption(
    "Ask questions about your PDFs and external webpages."
)

# -----------------------------
# Check Document Index
# -----------------------------

if not CHUNKS_FILE.exists():

    st.warning(
        "No index found. Run python ingest.py first."
    )

    st.stop()

# -----------------------------
# Initialize Chat History
# -----------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []

# -----------------------------
# Display Sources
# -----------------------------

def show_sources(sources):

    with st.expander("View retrieved sources"):

        for number, source in enumerate(
            sources,
            start=1
        ):

            if source["source_type"] == "pdf":

                st.markdown(

                    f"**[S{number}] PDF:** "
                    f"`{source['source']}` "
                    f"— Page {source['page']}"

                )

            else:

                st.markdown(

                    f"**[S{number}] Web:** "
                    f"[{source['source']}]"
                    f"({source['source']})"

                )

            preview = source["text"][:700]

            if len(source["text"]) > 700:
                preview += "..."

            st.caption(preview)

# -----------------------------
# Display Previous Messages
# -----------------------------

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            show_sources(
                message["sources"]
            )

# -----------------------------
# User Question
# -----------------------------

question = st.chat_input(
    "Ask a question about your documents..."
)

if question:

    # Display user message
    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                # Step 1: Retrieve relevant chunks
                retrieved = retrieve(

                    question,

                    top_k=TOP_K

                )

                # Step 2: Generate answer
                answer = generate_answer(

                    question,

                    retrieved

                )

                # Step 3: Display answer
                st.markdown(answer)

                # Step 4: Display sources
                if retrieved:

                    show_sources(
                        retrieved
                    )

                # Save assistant response
                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": retrieved

                })

            except Exception as exc:

                error_message = (
                    f"Something went wrong: {exc}"
                )

                st.error(error_message)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": error_message,

                    "sources": []

                })

# -----------------------------
# Clear Chat
# -----------------------------

if st.button("Clear Chat"):

    st.session_state.messages = []

    st.rerun()