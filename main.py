import argparse
import asyncio

from src.processor.transcript_processor import TranscriptProcessor
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.globals import set_debug
from langchain_classic.retrievers.multi_query import MultiQueryRetriever


from loguru import logger
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

load_dotenv()
set_debug(False)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


async def main(args: argparse.Namespace):
    endpoint = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        task="conversational",
        max_new_tokens=512,
        temperature=0.1,
    )

    llm = ChatHuggingFace(llm=endpoint)

    prompt = ChatPromptTemplate.from_template("""
    You are an expert video analysis assistant. Answer the user's question based on the provided combined context gathered from the video transcript (audio text).
    Make sure to be on point.
    Context:
    {context}

    Question: {question}
    Answer:
    """)

    QUERY_PROMPT = PromptTemplate(
        input_variables=["question"],
        template="""You are an AI language model assistant. Your task is to generate three 
different versions of the given user question to retrieve relevant documents from a vector database. 
By generating multiple perspectives on the user question, your goal is to help the user overcome 
some of the limitations of distance-based similarity search.

Provide these alternative questions separated by newlines.
Original question: {question}""",
    )

    transcript_processor = TranscriptProcessor()
    if args.url:
        logger.info(f"starting processing for {args.url}")
        await transcript_processor.process(args.url)
    elif args.query:
        text_retriever = transcript_processor.retriever(args.source)
        multi_query_retriever = MultiQueryRetriever.from_llm(
            retriever=text_retriever, llm=llm, prompt=QUERY_PROMPT
        )
        chain = (
            RunnableParallel(
                {
                    "context": multi_query_retriever | format_docs,
                    "question": RunnablePassthrough(),
                }
            )
            | prompt
            | llm
            | StrOutputParser()
        )

        response = await chain.ainvoke({"question": args.query})

        logger.info(response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="youtube video search")
    parser.add_argument("-u", "--url", type=str, default="", help="video url")
    parser.add_argument("-q", "--query", type=str, default="", help="query")
    parser.add_argument(
        "-s",
        "--source",
        type=str,
        help="source url for querying, if not given search across all videos",
    )
    args = parser.parse_args()

    asyncio.run(main(args))
