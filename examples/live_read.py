"""Print live N100 IMU and AHRS samples."""

import asyncio
import sys

from fdilink import AsyncIMUReader


async def main(port: str) -> None:
    async with AsyncIMUReader(port) as reader:
        async for sample in reader:
            print(sample)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python examples/live_read.py PORT")
    try:
        asyncio.run(main(sys.argv[1]))
    except KeyboardInterrupt:
        pass
