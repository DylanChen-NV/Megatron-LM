"""Explicit per-model publication validation, separate from trainer/agent code.

The configured diagnostic runs once at a nonzero adapter version, in the
serialized native publication boundary. It never certifies logprob parity.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import uuid


def storage_inventory(writer):
    return {name:dict(pointer=p.data_ptr(),shape=list(p.shape),stride=list(p.stride()),dtype=str(p.dtype))
            for name,p in writer.model.named_parameters() if name in writer.modified_names}


def fingerprints(writer, chunk_bytes=64*1024*1024):
    """Bound host staging; hash the logical bytes of every actual native target."""
    import torch
    if type(chunk_bytes) is not int or chunk_bytes<=0:raise ValueError('Positive hash chunk size required')
    values={}
    for name,p in sorted(writer.model.named_parameters()):
        if name not in writer.modified_names:continue
        raw=p.detach().contiguous().view(torch.uint8).reshape(-1)
        digest=hashlib.sha256()
        for begin in range(0,raw.numel(),chunk_bytes):
            digest.update(raw[begin:begin+chunk_bytes].to('cpu',copy=True).numpy().tobytes())
        values[name]=dict(shape=list(p.shape),stride=list(p.stride()),dtype=str(p.dtype),
                          bytes=raw.numel(),sha256=digest.hexdigest())
    if set(values)!=set(writer.modified_names) or not values:
        raise RuntimeError('Native mutable inventory is incomplete')
    return values


def validate_nonzero_publication(writer,tensors,config,version):
    """Real Writer + real model + real native loaders, no mocked packing.

    This writes reference and candidate values to the same native storages at
    the same policy version. Successful return ends with candidate bytes.
    The caller then performs its normal final candidate publish/attestation.
    """
    import torch
    from .serving import Writer
    if writer.publish_implementation!='triton_exact':raise ValueError('Candidate backend is not selected')
    if getattr(writer,'_native_validation_done',False):raise RuntimeError('Validation already completed')
    # Zero-version tests cannot validate the updated policy's rounding path.
    if type(version) is not int or version<0:raise ValueError('Invalid validation policy version')
    if version==0:return dict(status='DEFERRED_UNTIL_NONZERO_VERSION',policy_version=version)
    b_values=[value for name,value in tensors.items()
              if name.endswith(('.lora_B.weight','.lora_gate_up_B.weight','.lora_down_B.weight'))]
    if not b_values or not any(bool(torch.count_nonzero(b).item()) for b in b_values):
        raise RuntimeError('Nonzero policy version has no observable nonzero B factors')
    reference=Writer(writer.model,writer.checkpoint,writer.device,layer_ids=writer.layer_ids,
                     publish_implementation='reference')
    before=storage_inventory(writer);samples=[];started=time.perf_counter()
    # First pair qualifies real native packing. Second pair measures warm paths.
    baseline=None;hash_wall_s=0.
    for ordinal,(label,publisher) in enumerate((('reference',reference),('triton_exact',writer),
                                               ('reference',reference),('triton_exact',writer))):
        receipt=publisher.publish(tensors,config,version)
        samples.append(dict(ordinal=ordinal,implementation=label,receipt=dict(receipt)))
        if ordinal<2:
            hash_started=time.perf_counter();observed=fingerprints(writer)
            hash_wall_s+=time.perf_counter()-hash_started
            if baseline is None:baseline=observed
            elif baseline!=observed:
                unequal=[name for name in baseline if baseline[name]!=observed.get(name)]
                raise RuntimeError('Native packed reference/candidate differ: '+repr(unequal[:8]))
        if storage_inventory(writer)!=before:
            raise RuntimeError('Validation changed native parameter storage/geometry')
    writer._native_validation_done=True
    return dict(status='NATIVE_PACKED_EQUAL',policy_version=version,nonzero_b_verified=True,
        native_parameters=len(baseline),native_bytes=sum(row['bytes'] for row in baseline.values()),
        fingerprint=baseline,storage_inventory=before,samples=samples,
        warm_reference_wall_s=samples[2]['receipt']['merge_and_pack_wall_s'],
        warm_candidate_wall_s=samples[3]['receipt']['merge_and_pack_wall_s'],
        diagnostic_wall_s=time.perf_counter()-started,hash_wall_s=hash_wall_s,
        equality_method='SHA256 of every mutable native parameter logical byte after full native loading/packing',
        scope='Receiver merge/pack/copy wall; excludes export/transport/weights_image; logprob parity is independently required')


def persist_receipt(directory,writer,measurement,**bindings):
    """No absolute project/runtime-cache path is built into the model feature."""
    path=Path(directory)
    if not path.is_absolute():raise ValueError('Explicit absolute receipt directory required')
    path.mkdir(parents=True,exist_ok=True)
    host=socket.gethostname();name='{}-pid{}-v{}-{}.json'.format(host,os.getpid(),writer.version,uuid.uuid4().hex)
    output=dict(schema=1,host=host,pid=os.getpid(),device=str(writer.device),policy_version=writer.version,
        implementation=writer.publish_implementation,measurement=measurement,**bindings)
    with (path/name).open('x') as f:json.dump(output,f,indent=2)
