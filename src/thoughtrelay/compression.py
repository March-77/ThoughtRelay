"""THOUGHTRELAY Zstandard 压缩封装。"""

import zstandard as zstd

from .types import CompressionLevel

# 每个压缩级别预构建的压缩器
_COMPRESSORS = {
    CompressionLevel.FAST: zstd.ZstdCompressor(level=CompressionLevel.FAST.value),
    CompressionLevel.BALANCED: zstd.ZstdCompressor(level=CompressionLevel.BALANCED.value),
    CompressionLevel.MAX: zstd.ZstdCompressor(level=CompressionLevel.MAX.value),
}

_DECOMPRESSOR = zstd.ZstdDecompressor()


def compress(data: bytes, level: CompressionLevel = CompressionLevel.BALANCED) -> bytes:
    """使用 zstd 以指定级别压缩数据。"""
    if level == CompressionLevel.NONE:
        return data
    return _COMPRESSORS[level].compress(data)


def decompress(data: bytes) -> bytes:
    """解压 zstd 压缩的数据。"""
    return _DECOMPRESSOR.decompress(data)
