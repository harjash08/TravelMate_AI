import asyncio
import uvicorn

from main import app


async def start_server():
    config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=8000,
        loop="asyncio"
    )

    server = uvicorn.Server(config)

    await server.serve()


if __name__ == "__main__":

    with asyncio.Runner(
        loop_factory=asyncio.SelectorEventLoop
    ) as runner:

        runner.run(start_server())