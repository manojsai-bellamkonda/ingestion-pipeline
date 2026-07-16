"""Embeds and upserts all chunks into Qdrant in one call."""

from typing import Generator, List, Tuple

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_voyageai import VoyageAIEmbeddings
from langchain_voyageai.embeddings import VOYAGE_TOTAL_TOKEN_LIMITS

from . import config

# Rough estimate; only used to size batches conservatively under the model's token
# limit, not for anything billed or user-facing.
_CHARS_PER_TOKEN_ESTIMATE = 4


class _NoNetworkTokenizerVoyageAIEmbeddings(VoyageAIEmbeddings):
    """VoyageAIEmbeddings, but batches by an estimated token count.

    The base class's `_build_batches` calls `self._client.tokenize(...)`, which
    fetches the model's tokenizer from Hugging Face Hub on first use. That's
    blocked on networks that filter/inspect access to huggingface.co (seen here:
    a TLS-inspecting corporate proxy returns 403 for the tokenizer file), even
    though it isn't needed for the actual Voyage embedding call — it only exists
    to size batches under the model's token limit. A character-count estimate is
    good enough for that.
    """

    def _build_batches(
        self, texts: List[str]
    ) -> Generator[Tuple[List[str], int], None, None]:
        max_tokens_per_batch = VOYAGE_TOTAL_TOKEN_LIMITS.get(self.model, 120_000)
        index = 0

        while index < len(texts):
            batch: List[str] = []
            batch_tokens = 0
            while (
                index < len(texts)
                and len(batch) < (self.batch_size or 1000)
                and batch_tokens < max_tokens_per_batch
            ):
                n_tokens = len(texts[index]) // _CHARS_PER_TOKEN_ESTIMATE
                if batch_tokens + n_tokens > max_tokens_per_batch and batch:
                    break
                batch_tokens += n_tokens
                batch.append(texts[index])
                index += 1

            yield batch, len(batch)


def store_documents(documents: List[Document]) -> QdrantVectorStore:
    embeddings = _NoNetworkTokenizerVoyageAIEmbeddings(model=config.EMBEDDING_MODEL)
    return QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        url=config.QDRANT_URL,
        collection_name=config.COLLECTION_NAME,
    )
