# import os
# from dotenv import load_dotenv
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from langchain_community.vectorstores import Chroma


# load_dotenv()

# class TrendAgent:
#     def __init__(self):
#         # LLM for topic extraction
#         self.llm = ChatOpenAI(model="gpt-4o", temperature=0)

#         # Persistent Vector Store for semantic deduplication
#         self.vector_db = Chroma(
#             collection_name="app_topics",
#             persist_directory="data/vector_db",
#             embedding_function=OpenAIEmbeddings()
#         )

#         # Seed topics to improve recall and avoid fragmentation
#         SEED_TOPICS = [
#             "Delivery issue",
#             "Delivery partner rude",
#             "Late delivery",
#             "Food stale",
#             "Food cold",
#             "Order cancelled",
#             "Refund not received",
#             "Maps not working",
#             "Instamart availability",
#             "Customer support unresponsive"
#         ]

#         self.vector_db.add_texts(SEED_TOPICS)
#         self.vector_db.persist()

#         # {date: {topic: count}}
#         self.daily_counts = {}

#     def deduplicate_and_assign(self, raw_review: str) -> str:
#     # TEMPORARY fallback without LLM (for demo only)
#         raw_review = raw_review.lower()

#         if "rude" in raw_review or "impolite" in raw_review:
#             return "Delivery partner rude"
#         if "late" in raw_review:
#             return "Late delivery"
#         if "stale" in raw_review:
#             return "Food stale"
#         if "cold" in raw_review:
#             return "Food cold"
#         if "cancel" in raw_review:
#             return "Order cancelled"
#         if "refund" in raw_review:
#             return "Refund not received"
#         if "map" in raw_review or "gps" in raw_review:
#             return "Maps not working"

#         return "Other feedback"

#         # 2. Semantic deduplication using vector similarity
#         results = self.vector_db.similarity_search_with_relevance_scores(
#             suggested_topic, k=1
#         )

#         if results and results[0][1] > 0.85:
#             canonical_topic = results[0][0].page_content
#         else:
#             self.vector_db.add_texts([suggested_topic])
#             self.vector_db.persist()
#             canonical_topic = suggested_topic

#         return canonical_topic

#     def process_daily_batch(self, date_str, reviews_list):
#         if date_str not in self.daily_counts:
#             self.daily_counts[date_str] = {}

#         for review in reviews_list:
#             topic = self.deduplicate_and_assign(review)
#             self.daily_counts[date_str][topic] = (
#                 self.daily_counts[date_str].get(topic, 0) + 1
#             )

# import os
# from dotenv import load_dotenv
# from langchain_community.vectorstores import Chroma
# # Use local HuggingFace embeddings instead of OpenAI
# from langchain_huggingface import HuggingFaceEmbeddings
# # Use local Ollama for the LLM
# from langchain_ollama import ChatOllama

# load_dotenv()

# class TrendAgent:
#     def __init__(self):
#         # 1. Initialize Local LLM (requires Ollama installed locally)
#         # Pull model first: 'ollama pull llama3'
#         self.llm = ChatOllama(model="llama3", temperature=0)

#         # 2. Local Embeddings (runs on your CPU/GPU, no API key)
#         self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#         # 3. Vector Store with Local Embeddings
#         self.vector_db = Chroma(
#             collection_name="app_topics",
#             persist_directory="data/vector_db",
#             embedding_function=self.embeddings
#         )

#         # Seed topics to avoid fragmentation
#         SEED_TOPICS = [
#             "Delivery issue", "Delivery partner rude", "Late delivery",
#             "Food stale", "Food cold", "Order cancelled",
#             "Refund not received", "Maps not working",
#             "Instamart availability", "Customer support unresponsive"
#         ]
        
#         # Check if DB is empty before adding seeds
#         if not self.vector_db.get()['ids']:
#             self.vector_db.add_texts(SEED_TOPICS)

#         self.daily_counts = {}

#     def deduplicate_and_assign(self, raw_review: str) -> str:
#         # 1. Use LLM to extract a clean topic
#         prompt = f"Identify the primary issue in one short phrase: '{raw_review}'. Return ONLY the phrase."
#         try:
#             suggested_topic = self.llm.invoke(prompt).content.strip()
#         except:
#             # Fallback to simple keyword logic if Ollama fails
#             return self._manual_fallback(raw_review)

#         # 2. Semantic deduplication using local vector similarity
#         results = self.vector_db.similarity_search_with_relevance_scores(
#             suggested_topic, k=1
#         )

#         # If similarity is high (>0.7), use the existing topic
#         if results and results[0][1] > 0.7:
#             return results[0][0].page_content
#         else:
#             # Otherwise, add this as a new evolving topic
#             self.vector_db.add_texts([suggested_topic])
#             return suggested_topic

#     def _manual_fallback(self, text):
#         text = text.lower()
#         if "rude" in text: return "Delivery partner rude"
#         if "late" in text: return "Late delivery"
#         if "stale" in text: return "Food stale"
#         return "Other feedback"

#     def process_daily_batch(self, date_str, reviews_list):
#         if date_str not in self.daily_counts:
#             self.daily_counts[date_str] = {}

#         for review in reviews_list:
#             topic = self.deduplicate_and_assign(review)
#             self.daily_counts[date_str][topic] = self.daily_counts[date_str].get(topic, 0) + 1
import os
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class TrendAgent:
    def __init__(self):
        # 1. Local Embeddings - Runs on your CPU (No API Key needed)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        # 2. Local Vector Store
        self.vector_db = Chroma(
            collection_name="app_topics",
            embedding_function=self.embeddings,
            persist_directory="./data/vector_db"
        )

        # Pre-seed common topics to guide the categorization
        self.SEED_TOPICS = [
            "Delivery Partner Behavior", "Late Delivery", "Refund Issues", 
            "App Crash", "Map/GPS Issues", "Payment Failure"
        ]
        if not self.vector_db.get()['ids']:
            self.vector_db.add_texts(self.SEED_TOPICS)

        self.daily_counts = {}

    def deduplicate_and_assign(self, review_text: str) -> str:
        # Use simple keyword extraction as the "extraction agent"
        # then use semantic similarity for the "deduplication agent"
        
        # 1. Basic cleaning
        review_text = review_text.lower()[:200] # Analyze first 200 chars

        # 2. Semantic Search: Find the closest existing topic in our DB
        results = self.vector_db.similarity_search_with_relevance_scores(review_text, k=1)
        
        # If we find a close match (score > 0.3-0.4 for this model), use it
        if results and results[0][1] > 0.35:
            return results[0][0].page_content
        
        # 3. If no match, we use a simple fallback or treat it as a new "Other" category
        # For a truly local "unsupervised" version, we'd add new topics here:
        # self.vector_db.add_texts([new_topic])
        return "General Feedback"

    def process_daily_batch(self, date_str, reviews_list):
        if date_str not in self.daily_counts:
            self.daily_counts[date_str] = {}

        for review in reviews_list:
            canonical_topic = self.deduplicate_and_assign(review)
            self.daily_counts[date_str][canonical_topic] = self.daily_counts[date_str].get(canonical_topic, 0) + 1