"""
Legal Document Retrieval Engine - Hybrid Vector Search System

This module implements a sophisticated retrieval system for legal documents using
hybrid vector search (dense + sparse embeddings) with advanced reranking and filtering.

Key Components:
- get_vector_store(): Qdrant vector database initialization with hybrid indexing
- get_retriever(): Multi-stage retrieval pipeline with query expansion and compression
- load_embeddings(): Cached HuggingFace embedding model loading
- get_reranker(): FlashRank model for result reranking

Features:
- Hybrid search combining semantic (dense) and keyword (sparse) retrieval
- Multi-query expansion for comprehensive search coverage
- Contextual compression to reduce token usage
- Payload filtering by legal act and section
- Dynamic thresholding based on legal domain
- GPU acceleration support with CUDA fallback
"""

from loguru import logger
from .prompts import mqr_prompt
from functools import lru_cache
from qdrant_client.http import models
from qdrant_client import QdrantClient
from .utils import StrictLegalQueryParser
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client.http.models import Distance, VectorParams, SparseVectorParams
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from langchain_classic.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
import os
from .config import DEVICE, EMBED_MODEL_ID, CACHE_DIR, HF_TOKEN, QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION

VECTOR_STORE = None  # Global vector store instance for caching

@lru_cache(maxsize=1)
def load_embeddings():
    """Load and cache the dense embedding model for semantic search.

    Uses HuggingFace's intfloat/e5-small-v2 model optimized for legal text understanding.
    Caches the heavy transformer model in memory to avoid reloads.

    Returns:
        HuggingFaceEmbeddings: Configured embedding model with GPU acceleration
    """
    logger.info("📡 Loading SentenceTransformer to RAM...")
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_ID,
        model_kwargs={'device': DEVICE, 'token': HF_TOKEN},
        encode_kwargs={'normalize_embeddings': True, 'batch_size': 32},
        # e5 is asymmetric: chunks are stored as "passage: ...", so queries need "query: "
        # (eval/core/check_retrieval: dense top-30 hit rate 0.79 -> 0.84 with the prefix)
        query_encode_kwargs={'normalize_embeddings': True, 'prompt': 'query: '},
        cache_folder=str(CACHE_DIR / "huggingface")
    )

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "20"))   # dense results per search, before reranking


@lru_cache(maxsize=1)
def get_reranker():
    """Load and cache the FlashRank reranking model.

    Uses the ms-marco-MiniLM-L-12-v2 model for re-ranking search results
    by relevance to improve answer quality.

    Returns:
        FlashrankRerank: Configured reranking model
    """
    logger.info("🚀 Warming up FlashRank: ms-marco-MiniLM-L-12-v2")
    return FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=10)
    
def get_vector_store():
    """Initialize and cache the Qdrant hybrid vector store for legal documents.

    Creates a Qdrant collection with hybrid indexing (dense + sparse vectors) optimized
    for legal text retrieval. Includes payload indexing for metadata filtering.

    Features:
    - Dense embeddings: Semantic search using e5-small-v2
    - Sparse embeddings: Keyword search using FastEmbed BM25
    - Payload filters: Filter by law_name and section metadata
    - Hybrid retrieval: Combines semantic and keyword search
    - SSL security: Encrypted connection to Qdrant Cloud

    Returns:
        QdrantVectorStore: Configured hybrid vector store instance

    Raises:
        Exception: If vector store initialization fails
    """
    global VECTOR_STORE
    if VECTOR_STORE: return VECTOR_STORE

    logger.info("🛠️  Initializing Hybrid Vector Engine...")

    try:
        # Load the dense embedding model
        embeddings = load_embeddings()
        logger.debug(f"✅  Dense Embeddings loaded on {DEVICE}")

        # Initialize sparse embeddings for keyword search
        sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25", cache_dir=str(CACHE_DIR / "fastembed"))
        logger.debug("✅  Sparse BM25 Embeddings ready")

        # Connect to Qdrant Cloud with authentication
        # timeout=30 prevents indefinite hangs when Qdrant wakes from inactivity sleep
        client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)
        collection_name = QDRANT_COLLECTION

        # Check if collection exists, create if not
        collections = client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)

        if not exists:
            logger.warning(f"⚠️  Collection '{collection_name}' not found. Creating schema...")
            # Create collection with hybrid vector configuration
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),  # Dense vectors
                sparse_vectors_config={"langchain-sparse": SparseVectorParams(index={"on_disk": True})}  # Sparse vectors
            )

            # Create payload indexes for efficient metadata filtering
            for field in ["metadata.law_name", "metadata.section"]:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

            logger.success(f"🆕  Schema created with Payload Indexing for '{collection_name}'")
        else:
            info = client.get_collection(collection_name)
            logger.info(f"💡  Collection '{collection_name}' active with {info.points_count} points")

        # Initialize LangChain Qdrant vector store with hybrid configuration
        VECTOR_STORE = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,  # Dense embeddings
            sparse_embedding=sparse_embeddings,  # Sparse embeddings
            sparse_vector_name="langchain-sparse",  # Sparse vector field name
            retrieval_mode=RetrievalMode.HYBRID  # Enable hybrid search
        )
        return VECTOR_STORE
    except Exception as e:
        logger.critical(f"🛑  Failed to initialize Vector Store: {e}")
        raise

@lru_cache(maxsize=1)
def get_law_names() -> tuple[str, ...]:
    """Statutes actually present in the vector store (distinct metadata.law_name).

    The router's Act menu is built from this, so adding or updating a statute only
    needs the PDF re-ingested - no code change. Uses Qdrant's facet API on the
    existing keyword payload index.
    """
    vs = get_vector_store()
    res = vs.client.facet(collection_name=QDRANT_COLLECTION, key="metadata.law_name", limit=200, exact=True)
    names = tuple(sorted(h.value for h in res.hits if h.value))
    logger.info(f"📚 Statutes in '{QDRANT_COLLECTION}': {len(names)}")
    return names


def _law_filter(law_name_filter):
    """Qdrant payload filter for one Act or a list of Acts (OR); None for a global search."""
    if not law_name_filter:
        return None
    match = (models.MatchAny(any=law_name_filter) if isinstance(law_name_filter, list)
             else models.MatchValue(value=law_name_filter))
    return models.Filter(must=[models.FieldCondition(key="metadata.law_name", match=match)])


def hyde_candidates(passage: str, law_name_filter=None, k: int = 30):
    """Dense top-k for a hypothetical statute passage (HyDE). Stored chunks begin with
    "passage: ", so the passage is embedded the same way (document-to-document match)."""
    vs = get_vector_store()
    vec = vs.embeddings.embed_documents(["passage: " + passage])[0]
    return vs.max_marginal_relevance_search_by_vector(vec, k=k, fetch_k=k, lambda_mult=1.0,
                                                      filter=_law_filter(law_name_filter))


def get_retriever(llm_for_queries, law_name_filter=None, multi_query=True):
    """Create a multi-stage legal document retrieval pipeline.

    Builds a sophisticated retrieval system with query expansion, filtering,
    and reranking optimized for legal document search.

    Pipeline Stages:
    1. Multi-Query Expansion: Generate multiple search queries from user input
    2. Hybrid Retrieval: Combine dense (semantic) and sparse (keyword) search
    3. Payload Filtering: Filter results by legal act if specified
    4. Contextual Compression: Reduce token usage while preserving relevance
    5. FlashRank Reranking: Re-rank results by query relevance

    Args:
        llm_for_queries: Language model for generating expanded search queries
        law_name_filter: Optional filter for specific legal acts (e.g., "BNS", "CPC")

    Returns:
        ContextualCompressionRetriever: Configured retrieval pipeline
    """
    vs = get_vector_store()

    logger.debug("🔄  Configuring Multi-Query Expansion & FlashRank Reranker...")

    # Multi-query expansion prompt for comprehensive legal search
    MULTI_QUERY_PROMPT = mqr_prompt()

    # Dense top-k per search (MMR with lambda_mult=1.0 is plain relevance order). langchain-qdrant's
    # MMR searches the dense vector only, and MMR k=10 of 30 dropped expected sections before the
    # reranker saw them, so the reranker picks the final top 10 from all k. k=20 (was 30): the
    # reranker scores the union of 3 searches, and on the Space's 2 vCPUs that was most of the
    # answer time; 20 cut reranking ~35% with no test question lost (eval/core/check_rerank).
    search_kwargs={"k": RETRIEVAL_K, "fetch_k": RETRIEVAL_K, 'lambda_mult': 1.0}

    # Apply payload filtering if specific law requested
    if law_name_filter:
        logger.info(f"🎯 Applying Payload Filter: {law_name_filter}")
        if isinstance(law_name_filter, list):
            # Handle multiple law filters with OR logic
            match_logic = models.MatchAny(any=law_name_filter)
        else:
            # Single law filter
            match_logic = models.MatchValue(value=law_name_filter)
        search_kwargs["filter"] = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.law_name",  # Filter by law name metadata
                    match=match_logic
                )
            ]
        )

    base_ret = vs.as_retriever(search_type="mmr", search_kwargs=search_kwargs)
    compressor = get_reranker()
    if not multi_query or llm_for_queries is None:     # eval/core/check_retrieval: no LLM call
        return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=base_ret)

    # Add multi-query expansion for broader search coverage
    query_chain = MULTI_QUERY_PROMPT | llm_for_queries | StrictLegalQueryParser()
    # include_original: the user's own question is searched alongside the rewrites
    # (MultiQueryRetriever leaves it out by default).
    mq_ret = MultiQueryRetriever(retriever=base_ret, llm_chain=query_chain, parser_key='lines',
                                 include_original=True)

    # Apply contextual compression to reduce token usage

    logger.success("🚀  Retrieval Engine: Multi-Query + FlashRank Reranker is ready.")
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=mq_ret)