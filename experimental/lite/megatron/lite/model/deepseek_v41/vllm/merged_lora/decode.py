"""Single-pass native DQ with the reference FP32 multiply and final cast.

Only immutable base operands for the selected BF16 adjoint use this module.
The forward quantization rule and the BF16 GEMM reduction remain unchanged.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _decode(W,S,Y,N:tl.constexpr,M:tl.constexpr,WS0:tl.constexpr,WS1:tl.constexpr,
            SS0:tl.constexpr,SS1:tl.constexpr,MX:tl.constexpr,BLOCK:tl.constexpr=1024):
    index=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row,col=index//N,index%N
    if MX:
        raw=tl.load(W+row*WS0+(col//2)*WS1,index<M*N,other=0).to(tl.uint32)
        nib=(raw>>((col%2)*4))&15
        code=nib&7
        mag=tl.where(code==0,0.,tl.where(code==1,.5,tl.where(code==2,1.,tl.where(code==3,1.5,
            tl.where(code==4,2.,tl.where(code==5,3.,tl.where(code==6,4.,6.))))))).to(tl.float32)
        value=(mag.to(tl.uint32,bitcast=True)|((nib&8)<<28)).to(tl.float32,bitcast=True)
        sf=tl.load(S+row*SS0+(col//32)*SS1,index<M*N,other=127).to(tl.int32)
    else:
        raw=tl.load(W+row*WS0+col*WS1,index<M*N,other=0)
        value=raw.to(tl.float8e4nv,bitcast=True).to(tl.float32)
        sf=tl.load(S+(row//32)*SS0+(col//32)*SS1,index<M*N,other=127).to(tl.int32)
    # E8M0 conversion is an exact power of two for all finite release scales.
    # UE8M0 code zero is 2**-127, a subnormal FP32. Construct its exact
    # representation rather than exp2(), whose CUDA fast path flushes it.
    factor=tl.where(sf==0,0x00400000,sf<<23).to(tl.uint32).to(tl.float32,bitcast=True)
    out=value*factor
    tl.store(Y+index,out,index<M*N)


def decode(base,dtype=torch.float32,out=None):
    if not base.codes.is_cuda or len(base.shape)!=2 or base.kind not in ('mxfp4','fp8_block'):
        raise ValueError('Native 2D CUDA release weight required')
    if base.scales.dtype!=torch.float8_e8m0fnu:
        raise ValueError('Only the frozen UE8M0 release contract is supported')
    if dtype not in (torch.float32,torch.bfloat16):raise ValueError('Unexpected adjoint dtype')
    if out is None:out=torch.empty(base.shape,device=base.codes.device,dtype=dtype)
    if out.shape!=base.shape or out.dtype!=dtype or not out.is_contiguous():raise ValueError('Invalid destination')
    if out.device!=base.codes.device or base.scales.device!=base.codes.device:raise ValueError('Mismatched decode devices')
    from .core import _overlap
    if _overlap(out,base.codes) or _overlap(out,base.scales):raise ValueError('Decode destination overlaps immutable base')
    m,n=base.shape
    _decode[(triton.cdiv(m*n,1024),)](base.codes.view(torch.uint8),base.scales.view(torch.uint8),out,n,m,
        *base.codes.stride(),*base.scales.stride(),base.kind=='mxfp4',num_warps=4,enable_fp_fusion=False)
    return out
