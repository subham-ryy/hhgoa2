import inspect
from qdrant_client import QdrantClient, AsyncQdrantClient

sig = inspect.signature(QdrantClient.__init__)
print("=== QdrantClient.__init__ parameters ===")
for name, param in sig.parameters.items():
    default = param.default if param.default != param.empty else "(required)"
    print(f"  {name}: {default}")

print()
sig2 = inspect.signature(AsyncQdrantClient.__init__)
print("=== AsyncQdrantClient.__init__ parameters ===")
for name, param in sig2.parameters.items():
    default = param.default if param.default != param.empty else "(required)"
    print(f"  {name}: {default}")

# Test gRPC construction
print()
print("=== Testing gRPC client construction ===")
try:
    grpc_client = QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True)
    info = grpc_client.get_collections()
    print(f"gRPC sync client OK: {len(info.collections)} collections")
    grpc_client.close()
except Exception as e:
    print(f"gRPC sync client failed: {e}")

import asyncio
async def test_async_grpc():
    try:
        async_grpc = AsyncQdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True)
        info = await async_grpc.get_collections()
        print(f"gRPC async client OK: {len(info.collections)} collections")
        await async_grpc.close()
    except Exception as e:
        print(f"gRPC async client failed: {e}")

asyncio.run(test_async_grpc())
