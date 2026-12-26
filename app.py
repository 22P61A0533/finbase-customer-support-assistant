
import streamlit as st

from src.response_generator import generate_answer


# ---------------------------------------
# 1. Page configuration
# ---------------------------------------

st.set_page_config(
    page_title="FinBase Customer Support",
    page_icon="💬",
    layout="centered"
)


# ---------------------------------------
# 2. Initialize conversation history
# ---------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------------
# 3. Application heading
# ---------------------------------------

st.title("💬 FinBase Customer Support Assistant")

st.write(
    "Welcome to FinBase! Ask questions about our "
    "savings accounts, credit cards, loans, payments, "
    "fixed deposits and KYC policies."
)

st.caption(
    "Answers are generated using the provided "
    "FinBase policy documents."
)


# ---------------------------------------
# 4. Sidebar
# ---------------------------------------

with st.sidebar:

    st.header("About FinBase Assistant")

    st.write(
        "This AI assistant uses document retrieval "
        "and Google Gemini to answer customer questions."
    )

    st.divider()

    st.subheader("Knowledge Base")

    st.write("📄 6 FinBase policy documents")
    st.write("🔎 Hybrid Search: BM25 + Semantic Search")
    st.write("🤖 LLM: Google Gemini")

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):

        st.session_state.messages = []
        st.rerun()


# ---------------------------------------
# 5. Display welcome message
# ---------------------------------------

if not st.session_state.messages:

    st.info(
        "Hello! How can I help you today? "
        "You can ask me about FinBase products, "
        "services, fees and policies."
    )


# ---------------------------------------
# 6. Display previous messages
# ---------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View Sources"):

                    for source in sources:

                        st.write(
                            f"- {source['document']} "
                            f"(Page {source['page']})"
                        )


# ---------------------------------------
# 7. Accept customer question
# ---------------------------------------

question = st.chat_input(
    "Ask your FinBase question here..."
)


# ---------------------------------------
# 8. Generate assistant response
# ---------------------------------------

if question:

    # Display customer message
    with st.chat_message("user"):

        st.markdown(question)

    # Save customer message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching FinBase documents and generating answer..."
        ):

            try:

                result = generate_answer(question)

                answer = result["answer"]
                sources = result["sources"]

                generation_failed = False

            except Exception as error:

                print(
                    f"Response generation error: {error}"
                )

                answer = (
                    "Sorry, I couldn't process your question "
                    "right now. Please try again."
                )

                sources = []
                generation_failed = True

        # Display answer
        if generation_failed:

            st.error(answer)

        else:

            st.markdown(answer)

        # Display supporting documents
        if sources:

            with st.expander("📚 View Sources"):

                for source in sources:

                    st.write(
                        f"- {source['document']} "
                        f"(Page {source['page']})"
                    )

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
