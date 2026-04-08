"""THOUGHTRELAY codec roundtrip wrapper for benchmarks."""

import time
import uuid
from typing import Any, Tuple


def thoughtrelay_kv_roundtrip(
    past_kv: Any,
    session_id: str,
    src_agent: str,
    tgt_agent: str,
    model_name: str,
    identity: Any,
    device: str,
) -> Tuple[Any, float, int]:
    """Serialize KV-cache through the full THOUGHTRELAY codec and deserialize back.

    Returns (restored_kv, codec_time_ms, wire_bytes).
    """
    from thoughtrelay.codec import decode as thoughtrelay_decode
    from thoughtrelay.codec import encode_kv_cache
    from thoughtrelay.kv_cache import (
        deserialize_kv_cache,
        legacy_to_dynamic_cache,
        serialize_kv_cache,
    )
    from thoughtrelay.types import (
        THOUGHTRELAYMetadata,
        CommunicationMode,
        DataType,
        PayloadType,
    )

    codec_t0 = time.perf_counter()

    kv_bytes, kv_header = serialize_kv_cache(past_kv)

    metadata = THOUGHTRELAYMetadata(
        session_id=session_id,
        source_agent_id=src_agent,
        target_agent_id=tgt_agent,
        model_id=model_name,
        hidden_dim=identity.hidden_dim,
        num_layers=identity.num_layers,
        payload_type=PayloadType.KV_CACHE,
        dtype=DataType.FLOAT32,
        mode=CommunicationMode.LATENT,
    )

    wire_bytes = encode_kv_cache(kv_bytes, metadata)
    wire_size = len(wire_bytes)

    # Decode on "receiving" side
    thoughtrelay_msg = thoughtrelay_decode(wire_bytes)
    legacy_kv, _ = deserialize_kv_cache(thoughtrelay_msg.payload, device=device)
    restored_kv = legacy_to_dynamic_cache(legacy_kv)

    codec_time_ms = (time.perf_counter() - codec_t0) * 1000

    return restored_kv, codec_time_ms, wire_size
