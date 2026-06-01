from abc import ABC, abstractmethod
from langchain_core.vectorstores import VectorStoreRetriever


class Processor(ABC):
    @abstractmethod
    async def process(video_url: str):
        pass

    @abstractmethod
    async def retriever(source: str) -> VectorStoreRetriever:
        pass
