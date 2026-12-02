"""Encode a generation-scoped exact verifier result using the failed-row bitmap."""
import hashlib
import struct

import numpy as np


def key(case, worker, threshold, configuration):
    donor=case["donors"][worker]
    digest=hashlib.sha256()
    for s in (configuration,donor["generation"]):
        encoded=s.encode()
        digest.update(struct.pack("<I",len(encoded)))
        digest.update(encoded)
    digest.update(struct.pack("<d",threshold))
    for arr in (case["tokens"],case["matched"],[donor["map"][p] for p in case["matched"]],
                case["anchors"],case["mandatory"]):
        digest.update(struct.pack("<I",len(arr)))
        digest.update(np.asarray(arr,dtype="<u4").tobytes())
    return digest.digest()


def lookup(index, case, worker, threshold, configuration):
    payload=index.get(key(case,worker,threshold,configuration))
    if payload is None:
        return None
    n=len(case["matched"])
    if len(payload)!=(n+7)//8:
        raise ValueError("wrong bitmap length")
    fail=np.unpackbits(np.frombuffer(payload,dtype=np.uint8),bitorder="little",count=n)
    matched=np.asarray(case["matched"])[fail.astype(bool)]
    return sorted(case["mandatory"]+case["unmatched"]+matched.tolist())
