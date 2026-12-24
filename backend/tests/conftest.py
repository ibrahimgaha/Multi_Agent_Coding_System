import asyncio
import sys

# Async psycopg requires a selector loop on Windows, including TestClient's thread.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
