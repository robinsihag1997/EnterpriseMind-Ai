"""Fixed, beginner-friendly explanatory text shown across the dashboard.

Everything here is static application text (never user or document content), so it is
safe to render with ``st.markdown``. Keeping it in one module keeps the page code short
and lets the wording be reviewed in one place. No Streamlit import.
"""

# Display names for the workspace selector; the stored values stay unchanged.
WORKSPACE_LABELS = {
    "Assessment (read-only)": "Assessment documents (read-only)",
    "Mutable workspace": "Editable workspace (upload and manage)",
}
WORKSPACE_HELP = ("**Assessment documents** is the fixed NexaCore policy library used for the IIT Patna "
                  "evaluation; it cannot be changed. **Editable workspace** is a separate, private index "
                  "where you can upload, replace and delete your own documents.")
EDITABLE_WORKSPACE_NAME = "Editable workspace"

PAGE_ICONS = {
    "Overview": ":material/dashboard:",
    "AI Assistant": ":material/forum:",
    "Knowledge Base": ":material/folder_open:",
    "Document Ingestion": ":material/upload_file:",
    "Analytics and Evaluation": ":material/analytics:",
    "Settings": ":material/tune:",
    "Help and Glossary": ":material/help:",
}

# One sentence under each page title: what the page is for, in plain words.
PAGE_INTROS = {
    "Overview": "A snapshot of the system: what is loaded, whether it is ready, and where to go next.",
    "AI Assistant": "Ask questions in plain English and get answers backed by citations from company documents.",
    "Knowledge Base": "Browse the documents the assistant can read, and look inside each one.",
    "Document Ingestion": "Add, replace or remove documents in the editable workspace, then publish the update.",
    "Analytics and Evaluation": "How accurately the system answered a fixed set of test questions.",
    "Settings": "The models and settings currently in use. These are read-only in the dashboard.",
    "Help and Glossary": "New to EnterpriseMind AI? Start here for a quick tour and plain-language definitions.",
}

# Short sidebar captions under each navigation option.
PAGE_CAPTIONS = {
    "Overview": "System status at a glance",
    "AI Assistant": "Ask questions, get cited answers",
    "Knowledge Base": "Browse indexed documents",
    "Document Ingestion": "Upload and publish documents",
    "Analytics and Evaluation": "Measured test results",
    "Settings": "Models and configuration",
    "Help and Glossary": "Guide and definitions",
}

PRODUCT_SUMMARY = ("EnterpriseMind AI is a private, offline assistant for company knowledge. It reads your "
                   "organisation's documents, finds the passages relevant to a question, and writes an answer "
                   "that cites exactly where each fact came from. If the documents do not contain the answer, "
                   "it says so instead of guessing. Everything runs on this computer; nothing is sent to the internet.")

# (icon, title, explanation) for the "How it works" strip on the Overview page.
HOW_IT_WORKS = (
    (":material/description:", "1. Documents",
     "PDF, Word and text files are read and split into short passages."),
    (":material/database:", "2. Index",
     "Each passage is converted into a searchable form and stored locally."),
    (":material/search:", "3. Search",
     "Your question is matched against the passages by meaning and by keywords."),
    (":material/verified:", "4. Cited answer",
     "A local AI model answers using only the best passages, and every quote is checked."),
)

# (page, explanation) for the Overview shortcut cards.
NEXT_STEPS = (
    ("AI Assistant", "Ask a question about company policies."),
    ("Knowledge Base", "See which documents are available."),
    ("Document Ingestion", "Upload your own documents."),
    ("Help and Glossary", "Learn the terms used in this dashboard."),
)

QUICK_START = (
    "**Check the system is ready.** On **Overview**, the knowledge base status should say *Ready*.",
    "**Ask a question.** Open **AI Assistant**, click an example question or type your own at the bottom.",
    "**Read the answer and its sources.** Expand a source to see the exact quotation that supports the answer.",
    "**Ask a follow-up.** Questions like *“What about contractors?”* are understood in context.",
    "**Optional: use your own documents.** Switch to *Editable workspace* in the sidebar, then use "
    "**Document Ingestion** to upload, analyse and publish files.",
)

# (term, plain-language explanation)
GLOSSARY = (
    ("Knowledge base", "The collection of documents the assistant is allowed to read when answering."),
    ("Workspace", "A separate knowledge base. The assessment workspace is fixed; the editable workspace is yours to change."),
    ("Passage (chunk)", "A short section of a document. Documents are split into passages so the most relevant parts can be found quickly."),
    ("Embedding", "A list of numbers that captures the meaning of a passage, so passages with similar meaning can be found even when the wording differs."),
    ("Index", "The stored, searchable collection of passages and their embeddings."),
    ("Index generation", "One published version of the index. Publishing a change creates a new generation and switches to it in one step, so the assistant never sees a half-finished update."),
    ("Semantic search", "Finding passages with a similar meaning to the question."),
    ("Keyword search (BM25)", "Finding passages that contain the same important words as the question."),
    ("Hybrid search (RRF)", "Combining semantic and keyword results into one ranked list using Reciprocal Rank Fusion."),
    ("Reranking", "A second, more careful model re-orders the best search results so the most relevant passages come first."),
    ("Citation", "A reference such as [E1] that links a statement in the answer to the passage it came from."),
    ("Insufficient evidence", "The assistant could not find enough support in the documents, so it declines to answer instead of guessing."),
    ("Follow-up rewriting", "Turning a follow-up like “What about carry-forward?” into a complete question using recent conversation turns."),
    ("Intent routing", "Before searching, the assistant decides what kind of message you sent (greeting, policy question, "
                       "summary request, request for the document list, off-topic) and which earlier questions it depends on."),
    ("SHA-256 fingerprint", "A unique code computed from a file's bytes. It shows whether a file has changed since it was last processed."),
)

# Plain-language meaning of each answer status badge, keyed by result status.
STATUS_EXPLANATIONS = {
    "answered": "The answer is supported by the cited document passages shown below.",
    "insufficient_evidence": "The documents do not contain enough information to answer this reliably. "
                             "Try rephrasing, or ask about a topic the documents cover.",
    "clarification_needed": "The question was unclear in this conversation. Please ask it as a complete question.",
    "rewrite_failed": "The follow-up could not be linked to earlier questions. Please ask it as a complete question.",
    "validation_failed": "An answer was drafted but failed the citation checks, so it is not shown.",
    "operational_error": "A local service (model or index) was unavailable. Check that Ollama is running, then retry.",
    "direct_response": "A greeting, a question about the assistant, a request for the document list or an "
                       "off-topic question. These are answered directly, without searching the documents.",
}

ANSWER_GUIDE = (
    "**Status badge** — tells you at a glance whether the question was answered.",
    "**Sources used in this answer** — each source can be expanded to show the file, section and the exact "
    "quotation that supports the answer.",
    "**Retrieved evidence** — every passage the search found, how it was ranked, and which ones the model read.",
    "**Technical details** — turn on *Show technical details* in the sidebar to see timings, models and tokens.",
)

FAQ = (
    ("Why did the assistant say it could not answer?",
     "It only answers from the documents in the knowledge base. If no passage supports an answer, it says so "
     "rather than inventing one. Try a more specific question or check the Knowledge Base page."),
    ("Does a citation prove the answer is correct?",
     "No. The system checks that each quotation really appears in the cited passage. That proves the quote is "
     "genuine, not that the answer is complete or correctly reasoned. Always read the quoted source."),
    ("Which search method should I use?",
     "Keep the default, *Hybrid + reranking*. The other methods are available to compare results."),
    ("Is my data sent anywhere?",
     "No. The models run locally through Ollama, and the dashboard only listens on this computer (127.0.0.1)."),
    ("Why can't I upload documents?",
     "Uploads are only allowed in the *Editable workspace*. The assessment documents are read-only so the "
     "evaluation results stay reproducible."),
)
