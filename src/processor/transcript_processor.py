import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import models
from qdrant_client.models import Distance, VectorParams

from src.processor.processor import Processor
from langchain_community.document_loaders import YoutubeLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from loguru import logger
from langchain_huggingface import HuggingFaceEmbeddings


class TranscriptProcessor(Processor):
    def __init__(self):
        self._collection_name = os.getenv("TRANSCRIPT_COLLECTION_NAME")

        self.client = QdrantClient(url=os.getenv("QDRANT_URL"))
        self._create_collection()

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self._collection_name,
            embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
        )

    def _create_collection(self):
        if self.client.collection_exists(self._collection_name):
            logger.info(f"Collection {self._collection_name} already exists.")
            return
        self.client.create_collection(
            collection_name=self._collection_name,
            vectors_config=VectorParams(
                size=384,  # vector size for all-MiniLM-L6-v2,
                distance=Distance.COSINE,
            ),
        )
        logger.info(f"Created collection {self._collection_name}")

    async def process(self, video_url: str):
        """
        Takes video_url, loads the transcript.
        Chunk the transcript and store the embeddings in qdrant.
        """
        loader = YoutubeLoader.from_youtube_url(
            youtube_url=video_url, add_video_info=False
        )  # add_video_info gives metadata
        # load all the docs for the video
        docs: list[Document] = await loader.aload()

        # chunk the transcript
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        transcript_chunks = text_splitter.split_documents(docs)

        # load the chunks to vector db
        ids: list[str] = await self.vector_store.aadd_documents(
            documents=transcript_chunks
        )

        logger.debug(
            f"Ingestion completed for {loader.video_id}, uploaded chunks len: {len(ids)}, ids: {ids}"
        )

    def retriever(self, source: str = "") -> VectorStoreRetriever:
        filter = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.source",
                        match=models.MatchValue(
                            value=source,
                        ),
                    ),
                ]
            )
            if source
            else None
        )
        search_kwargs = {"k": 20}
        if filter:
            search_kwargs["filter"] = filter
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs,
        )
