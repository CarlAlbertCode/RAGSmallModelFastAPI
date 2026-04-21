import asyncio
from rag import get_rag_response


async def chat():
    print("RAG chat (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() in ["exit", "quit"]:
            break

        response = await get_rag_response(user_input)

        print(f"\nBot: {response}\n")


if __name__ == "__main__":
    asyncio.run(chat())
