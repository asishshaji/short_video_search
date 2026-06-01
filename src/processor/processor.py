from abc import ABC, abstractmethod


class Processor(ABC):
    @abstractmethod
    async def process(video_url: str):
        pass

    @abstractmethod
    async def ask(question: str) -> list:
        pass
