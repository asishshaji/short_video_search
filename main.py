import argparse
import asyncio
from src.processor.transcript_processor import TranscriptProcessor


from loguru import logger
from dotenv import load_dotenv

load_dotenv()


async def main(args: argparse.Namespace):
    transcript_processor = TranscriptProcessor()
    if args.url:
        logger.info(f"starting processing for {args.url}")
        await transcript_processor.process(args.url)
    elif args.query:
        await transcript_processor.ask(args.query, args.source)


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
