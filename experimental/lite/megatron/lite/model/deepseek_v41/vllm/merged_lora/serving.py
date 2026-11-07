"""Candidate-only native serving weight publisher, with original base retained.

This module does not change generation/IPC APIs by itself. Its writer must pass
native packing, graph and full logprob validation before being enabled in RL.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import time
import re

import torch

from .core import NativeCodec, PackedWeight, canonical_fp32_merge, merge_into
from ..merge_config import canonical_scale
from ..merge_config import normalize_merge_config


def install_merged_adapter(runner, tensors, config, manifest):
    """Explicit receiver backend, invoked only after the IPC manifest is checked."""
    header = dict(config['_mlite_merged'])
    declared_contract = header.pop('contract_sha256')
    observed_scale = header.pop('scale')
    contract = normalize_merge_config(header)
    if not contract.enabled or contract.fingerprint() != declared_contract:
        raise ValueError('Unknown merged deployment numerical contract')
    canonical_scale(config['r'], config['lora_alpha'], observed_scale)
    if runner.vllm_config.lora_config is not None:
        raise ValueError('Merged serving requires the unmerged vLLM LoRA path disabled')
    layer_ids = set()
    for name in config['target_modules']:
        match = re.fullmatch(r'language_model\.model\.layers\.(\d+)\.(?:attn|ffn)\..+', name)
        if match is None:
            raise ValueError('Unsupported merged serving target: '+name)
        layer_ids.add(int(match.group(1)))
    checkpoint = Path(runner.vllm_config.model_config.model)
    writer = getattr(runner, '_mlite_merged_writer', None)
    if writer is None:
        writer = Writer(runner.model, checkpoint, runner.device, layer_ids=layer_ids,
                        publish_implementation=contract.publish_implementation)
        runner._mlite_merged_writer = writer
    elif writer.checkpoint != checkpoint or writer.layer_ids != tuple(sorted(layer_ids)):
        raise ValueError('Merged serving base/targets changed without rebuilding the model')
    if writer.publish_implementation != contract.publish_implementation:
        raise ValueError('Merged publisher implementation changed during serving')
    peft = dict(r=config['r'], lora_alpha=config['lora_alpha'], scale=observed_scale)
    validation = None
    if contract.validate_native_publish_once and not getattr(writer, '_native_validation_done', False):
        from .publication_validation import validate_nonzero_publication

        validation = validate_nonzero_publication(writer, tensors, peft, manifest['policy_version'])
    measurement = writer.publish(tensors, peft, manifest['policy_version'])
    torch.cuda.synchronize()
    if validation is not None:
        measurement['native_publication_validation'] = validation
    writer.bind_publication(manifest['base_manifest_sha256'], config['_mlite_ds41']['sha256'],
                            declared_contract)
    if contract.publish_report_dir is not None:
        from .publication_validation import persist_receipt

        persist_receipt(contract.publish_report_dir, writer, measurement,
                        manifest_sha256=config['_mlite_ds41']['sha256'],
                        base_manifest_sha256=manifest['base_manifest_sha256'],
                        contract_sha256=declared_contract)
    tensors.clear()
    return measurement


class Writer:
    def __init__(self, model, checkpoint, device, *, layer_ids, publish_implementation='reference'):
        from safetensors import safe_open
        text = getattr(model, 'language_model', model)
        self.model = model
        if publish_implementation not in ('reference', 'triton_exact'):
            raise ValueError('Unknown merged publisher implementation')
        self.publish_implementation = publish_implementation
        self.layers = text.model.layers
        self.layer_ids = tuple(sorted(set(layer_ids)))
        if (not self.layer_ids or any(type(i) is not int or i < 0 or i >= len(self.layers)
                                     for i in self.layer_ids)):
            raise ValueError('Merged serving requires explicit configured layer IDs')
        self.checkpoint, self.device = Path(checkpoint), device
        self.index = json.loads((self.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
        self._open, self.handles, self.bases = safe_open, ExitStack(), {}
        self.files, self.version = {}, None
        mutable = set()
        for i in self.layer_ids:
            attention, native = self.layers[i].attn, self.layers[i].ffn.experts
            for name in ('fused_wqa_wkv', 'wq_b', 'wo_a', 'wo_b'):
                owner = getattr(attention, name)
                mutable.update(id(getattr(owner, key)) for key in ('weight', 'weight_scale'))
            for name in ('w13_weight', 'w13_weight_scale', 'w2_weight', 'w2_weight_scale',
                         'shared_l1_weight', 'shared_l1_weight_scale', 'shared_l2_weight', 'shared_l2_weight_scale'):
                mutable.add(id(getattr(native, name)))
        self.modified_names = {name for name, value in model.named_parameters() if id(value) in mutable}
        if len(self.modified_names) != len(self.layer_ids) * 16:
            raise ValueError('Unexpected native mutable-parameter inventory')
        self.last_receipt = None
        self._published = None
        self._published_pointers = None

    def tensor(self, name):
        filename = self.index[name]
        if filename not in self.files:
            self.files[filename] = self.handles.enter_context(
                self._open(str(self.checkpoint / filename), framework='pt', device='cpu'))
        # Immutable CPU mapping; move only the matrix currently being merged.
        # Do not retain a second full merged-layer base on rollout GPUs.
        return self.files[filename].get_tensor(name)

    def original(self, name, kind, pair=False):
        if name not in self.bases:
            if pair:
                first = self.tensor(name + '.w1.weight')
                second = self.tensor(name + '.w3.weight')
                codes = torch.cat((first, second))
                scales = torch.cat((self.tensor(name + '.w1.scale'), self.tensor(name + '.w3.scale')))
            else:
                codes, scales = self.tensor(name + '.weight'), self.tensor(name + '.scale')
            codes = codes.reshape(-1, codes.shape[-1])
            scales = scales.reshape(-1, scales.shape[-1])
            if kind == 'mxfp4' and codes.dtype == torch.uint8:
                codes = codes.view(torch.int8)
            columns = codes.shape[-1] * (2 if kind == 'mxfp4' else 1)
            self.bases[name] = PackedWeight(codes, scales, kind, (codes.shape[0], columns))
        return self.bases[name]

    def merge(self, base, a, b, scale, name):
        base = PackedWeight(base.codes.to(self.device), base.scales.to(self.device),
                            base.kind, base.shape)
        destination = PackedWeight(torch.empty_like(base.codes), torch.empty_like(base.scales),
                                   base.kind, base.shape)
        implementation = merge_into
        if self.publish_implementation == 'triton_exact':
            from .fast_ptq import merge_into as implementation
        implementation(base, a, b, scale, destination, NativeCodec(base.kind), block_rows=256)
        return destination

    def dense(self, layer, packed):
        from vllm.model_executor.kernels.linear.mxfp8.batch_invariant import _uses_tensor_core
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale
        if tuple(layer.weight.shape) != packed.shape or layer.weight.dtype != packed.codes.dtype:
            raise ValueError('Unsupported native dense layout')
        sf = packed.scales.view(torch.uint8).repeat_interleave(32, 0)
        if _uses_tensor_core(packed.shape):
            sf = swizzle_mxfp8_scale(sf, *packed.shape)
        if tuple(layer.weight_scale.shape) != tuple(sf.shape) or layer.weight_scale.dtype != sf.dtype:
            raise ValueError('Unsupported native dense scale layout')
        layer.weight.copy_(packed.codes)
        layer.weight_scale.copy_(sf)

    def grouped_output(self, layer, packed, groups):
        from vllm.model_executor.layers.quantization.utils.fp8_utils import deepgemm_post_process_fp8_weight_block
        codes, scales = deepgemm_post_process_fp8_weight_block(
            packed.codes.clone(), packed.scales.clone(), (32, 32), True,
            is_bmm=True, bmm_batch_size=groups)
        if layer.weight.shape != codes.shape or layer.weight_scale.shape != scales.shape:
            raise ValueError('Unsupported native wo_a layout')
        layer.weight.copy_(codes)
        layer.weight_scale.copy_(scales)

    @torch.inference_mode()
    @canonical_fp32_merge()
    def publish(self, tensors, config, version):
        if self.version is not None and version not in (self.version, self.version + 1):
            raise ValueError('Merged rollout needs monotonic versions or explicit restore')
        if type(version) is not int or version < 0:
            raise ValueError('Invalid policy version')
        if torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError('Canonical merge requires TF32 off')
        scale = canonical_scale(config['r'], config['lora_alpha'], config.get('scale'))
        # A failed partial write invalidates the old attestation as well.
        self.last_receipt, self._published = None, None
        gpu = {}
        def factor(name):
            if name not in gpu:
                value = tensors[name]
                if value.dtype != torch.bfloat16:
                    raise TypeError('Expected raw unscaled BF16 factors')
                gpu[name] = value.to(self.device)
            return gpu[name]
        def adapters(stem):
            return factor(stem + '.lora_A.weight'), factor(stem + '.lora_B.weight')
        pointers = {name: (p.data_ptr(), p.shape, p.stride(), p.dtype)
                    for name, p in self.model.named_parameters() if not p.is_meta}
        torch.cuda.synchronize()
        started = time.perf_counter()
        projected, experts_written, peak_host_base_tensor_bytes = 0, 0, 0
        for i in self.layer_ids:
            block = self.layers[i]
            attention = block.attn
            qkv = []
            for name in ('wq_a', 'wkv'):
                stem = 'layers.%d.attn.%s' % (i, name)
                qkv.append(self.merge(self.original(stem, 'fp8_block'), *adapters(stem), scale, stem))
            packed = PackedWeight(torch.cat([p.codes for p in qkv]), torch.cat([p.scales for p in qkv]),
                                  'fp8_block', (sum(p.shape[0] for p in qkv), qkv[0].shape[1]))
            self.dense(attention.fused_wqa_wkv, packed)
            for name in ('wq_b', 'wo_b'):
                stem = 'layers.%d.attn.%s' % (i, name)
                self.dense(getattr(attention, name), self.merge(self.original(stem, 'fp8_block'),
                                                               *adapters(stem), scale, stem))
            stem = 'layers.%d.attn.wo_a' % i
            base = self.original(stem, 'fp8_block')
            a, b = adapters(stem)
            if a.ndim != 3 or b.ndim != 3:
                raise ValueError('Grouped wo_a expects raw [groups, rank, width] factors')
            from .core import _slice_rows
            rows = base.shape[0] // a.shape[0]
            pieces = [self.merge(_slice_rows(base, g*rows, (g+1)*rows), a[g], b[g], scale,
                                 stem + '.group%d' % g)
                      for g in range(a.shape[0])]
            wo = PackedWeight(torch.cat([p.codes for p in pieces]), torch.cat([p.scales for p in pieces]),
                              base.kind, base.shape)
            self.grouped_output(attention.wo_a, wo, a.shape[0])
            projected += 4
            native = block.ffn.experts
            for name in ('w1', 'w3', 'w2'):
                stem = 'layers.%d.ffn.shared_experts.%s' % (i, name)
                merged = self.merge(self.original(stem, 'fp8_block'), *adapters(stem), scale, stem)
                suffix = 'shared_l2' if name == 'w2' else 'shared_l1'
                native.shared_weight_loader(getattr(native, suffix + '_weight'), merged.codes, stem + '.weight')
                native.shared_weight_loader(getattr(native, suffix + '_weight_scale'), merged.scales,
                                             stem + '.weight_scale')
            shared_stem = 'layers.%d.ffn.experts' % i
            common_a = factor(shared_stem + '.lora_gate_up_A.weight')
            common_b = factor(shared_stem + '.lora_down_B.weight')
            for expert in range(native.experts_start_idx, native.experts_end_idx):
                ids = native._map_global_expert_id(expert)
                if len(ids) != 1:
                    raise ValueError('Candidate requires fixed contiguous EP placement without EPLB')
                local = ids[0]
                stem = shared_stem + ('.%d' % expert)
                first = self.merge(self.original(stem, 'mxfp4', pair=True), common_a,
                                   factor(stem + '.lora_gate_up_B.weight'), scale, stem + '.w13')
                half = first.shape[0] // 2
                for name, sl in (('w1', slice(None, half)), ('w3', slice(half, None))):
                    native._load_weight(native.w13_weight[local], first.codes[sl], name, False)
                    native._load_weight(native.w13_weight_scale[local], first.scales[sl], name, True)
                down = self.merge(self.original(stem + '.w2', 'mxfp4'),
                                  factor(stem + '.lora_down_A.weight'), common_b, scale, stem + '.w2')
                native._load_weight(native.w2_weight[local], down.codes, 'w2', False)
                native._load_weight(native.w2_weight_scale[local], down.scales, 'w2', True)
                experts_written += 1
            peak_host_base_tensor_bytes = max(peak_host_base_tensor_bytes,
                sum(p.codes.numel()*p.codes.element_size() + p.scales.numel()*p.scales.element_size()
                    for p in self.bases.values()))
            self.bases.clear()
            self.files.clear()
            self.handles.close()
            self.handles = ExitStack()
        torch.cuda.synchronize()
        after = {name: (p.data_ptr(), p.shape, p.stride(), p.dtype)
                 for name, p in self.model.named_parameters() if not p.is_meta}
        if pointers != after:
            raise RuntimeError('Native publication changed CUDA Graph parameter storage')
        self._published_pointers = {name: value for name, value in after.items()
                                    if name in self.modified_names}
        self.version = version
        self.last_receipt = dict(policy_version=version, merge_and_pack_wall_s=time.perf_counter()-started,
            publish_implementation=self.publish_implementation,
            attention_projections=projected, routed_experts=experts_written,
            gpu_factor_bytes=sum(t.numel()*t.element_size() for t in gpu.values()),
            peak_layer_host_base_tensor_bytes=peak_host_base_tensor_bytes,
            native_address_check='passed', mode='merged_native_weights',
            full_logprob_parity_status='not_measured_by_weight_publisher')
        # These are reconstructible from the immutable release. Releasing them
        # avoids multiplying the actor's known host-memory growth by rollout EP.
        self.bases.clear()
        self.files.clear()
        self.handles.close()
        self.handles = ExitStack()
        return self.last_receipt

    def bind_publication(self, base_sha256, manifest_sha256, contract_sha256):
        if self.last_receipt is None or self.last_receipt['policy_version'] != self.version:
            raise RuntimeError('Cannot attest an incomplete merged publication')
        self._published = dict(mode='merged_native_weights', policy_version=self.version,
            base_manifest_sha256=base_sha256, manifest_sha256=manifest_sha256,
            contract_sha256=contract_sha256,
            native_address_check=self.last_receipt['native_address_check'])

    def active_policy(self):
        if self._published is None:
            return None
        current = {name: (p.data_ptr(), p.shape, p.stride(), p.dtype)
                   for name, p in self.model.named_parameters() if name in self.modified_names}
        if current != self._published_pointers or self.version != self._published['policy_version']:
            raise RuntimeError('Active merged policy storage/version changed')
        return dict(self._published)

    def restore(self):
        """A checkpoint restore explicitly resets publication ordering."""
        self.version = None
        self.last_receipt = None
        self._published = None
        self._published_pointers = None
