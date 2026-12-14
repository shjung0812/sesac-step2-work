"""Create the Solar Embedding 2 object used by this RAG exercise."""

from dotenv import load_dotenv
from langchain_upstage import UpstageEmbeddings


def create_embeddings() -> UpstageEmbeddings:
    """Load the day08 API key from the environment and create the embedder."""
    load_dotenv()
    return UpstageEmbeddings(model="solar-embedding-2")


def main() -> None:
    embeddings = create_embeddings()
    print(f"임베딩 객체 생성 완료: {embeddings.model}")


if __name__ == "__main__":
    main()
