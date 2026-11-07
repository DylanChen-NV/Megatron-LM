"""Opt-in native publisher: canonical FP32 BA plus fused deployment PTQ.

Bitwise equality is a test requirement, not assumed by this implementation.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .core import (NativeCodec, canonical_fp32_merge, fast_merge_eligible,
                   merge_into as reference_merge_into, validate_merge)


@triton.jit
def _release_scale(sf):
    # Native UE8M0 conversion, including its exact subnormal code zero.
    bits=tl.where(sf==0,0x00400000,sf<<23).to(tl.uint32)
    return bits.to(tl.float32,bitcast=True)


@triton.jit
def _ptq_scale(exponent):
    # The pinned ATen CUDA exp2f(-127) is one subnormal ulp below 2**-127.
    # This is distinct from decoding native UE8M0 and belongs to the frozen
    # PTQ arithmetic. Do not replace both paths with one mathematical formula.
    minimum=tl.full((),0x003fffff,tl.uint32).to(tl.float32,bitcast=True)
    return tl.where(exponent==-127.,minimum,libdevice.exp2(exponent))


@triton.jit
def _mxfp4(W,S,D,O,OS,N:tl.constexpr,M:tl.constexpr,SCALE:tl.constexpr,R:tl.constexpr=4,G:tl.constexpr=8):
    rr=tl.program_id(0)*R+tl.arange(0,R)
    gg=tl.program_id(1)*G+tl.arange(0,G)
    cc=gg[None,:,None]*32+tl.arange(0,32)[None,None,:]
    row=rr[:,None,None]
    mask=(row<M)&(cc<N)
    byte=tl.load(W+row*(N//2)+cc//2,mask=mask,other=0).to(tl.uint32)
    nib=(byte>>((cc%2)*4))&15
    code=nib&7
    mag=tl.where(code==0,0.,tl.where(code==1,.5,tl.where(code==2,1.,tl.where(code==3,1.5,
        tl.where(code==4,2.,tl.where(code==5,3.,tl.where(code==6,4.,6.)))))))
    mag=mag.to(tl.float32)
    signed=(mag.to(tl.uint32,bitcast=True)|((nib&8)<<28)).to(tl.float32,bitcast=True)
    sf=tl.load(S+rr[:,None]*(N//32)+gg[None,:],mask=(rr[:,None]<M)&(gg[None,:]<N//32),other=127).to(tl.int32)
    original=signed*_release_scale(sf)[:,:,None]
    delta=tl.load(D+row*N+cc,mask=mask,other=0)
    merged=original+delta*SCALE
    amax=tl.max(tl.abs(merged),axis=2)
    # ATen's CUDA Tensor/scalar division uses a rounded FP32 reciprocal
    # multiply. A correctly rounded divide is *different* at scale boundaries.
    exponent=tl.ceil(tl.maximum(libdevice.log2(amax*(1./6.)), -127.))
    factor=_ptq_scale(exponent)
    z=tl.div_rn(merged,factor[:,:,None])
    az=tl.abs(z)
    idx=(az>.25).to(tl.uint32)+(az>.75).to(tl.uint32)+(az>1.25).to(tl.uint32)+\
        (az>1.75).to(tl.uint32)+(az>2.5).to(tl.uint32)+(az>3.5).to(tl.uint32)+(az>5.).to(tl.uint32)
    bits=idx|((z.to(tl.uint32,bitcast=True)>>28)&8)
    packed=tl.sum(bits.reshape((R,G,16,2))<<(tl.arange(0,2)[None,None,None,:]*4),axis=3)
    offsets=rr[:,None,None]*(N//2)+gg[None,:,None]*16+tl.arange(0,16)[None,None,:]
    tl.store(O+offsets,packed.to(tl.uint8),mask=(rr[:,None,None]<M)&(gg[None,:,None]<N//32))
    tl.store(OS+rr[:,None]*(N//32)+gg[None,:],(exponent+127.).to(tl.uint8),
             mask=(rr[:,None]<M)&(gg[None,:]<N//32))


@triton.jit
def _fp8(W,S,D,O,OS,N:tl.constexpr,M:tl.constexpr,SCALE:tl.constexpr):
    rr=tl.program_id(0)*32+tl.arange(0,32)
    cc=tl.program_id(1)*32+tl.arange(0,32)
    offsets=rr[:,None]*N+cc[None,:]
    mask=(rr[:,None]<M)&(cc[None,:]<N)
    base=tl.load(W+offsets,mask=mask,other=0).to(tl.float8e4nv,bitcast=True).to(tl.float32)
    sf=tl.load(S+tl.program_id(0)*(N//32)+tl.program_id(1)).to(tl.int32)
    original=base*_release_scale(sf)
    delta=tl.load(D+offsets,mask=mask,other=0)
    merged=original+delta*SCALE
    amax=tl.max(tl.max(tl.abs(merged),axis=1),axis=0)
    scale=tl.maximum(amax,1.e-4)*(1./448.)
    exponent=tl.minimum(tl.maximum(tl.ceil(libdevice.log2(scale)),-127.),127.)
    factor=_ptq_scale(exponent)
    z=tl.minimum(tl.maximum(tl.div_rn(merged,factor),-448.),448.)
    code=z.to(tl.float8e4nv).to(tl.uint8,bitcast=True)
    tl.store(O+offsets,code,mask=mask)
    tl.store(OS+tl.program_id(0)*(N//32)+tl.program_id(1),(exponent+127.).to(tl.uint8))


def fused_encode(base, delta, scale, destination):
    m,n=base.shape
    if base.kind=='mxfp4':
        _mxfp4[(triton.cdiv(m,4),triton.cdiv(n,256))](base.codes.view(torch.uint8),base.scales.view(torch.uint8),
            delta,destination.codes.view(torch.uint8),destination.scales.view(torch.uint8),n,m,float(scale),
            enable_fp_fusion=False,num_warps=4)
    elif base.kind=='fp8_block':
        _fp8[(triton.cdiv(m,32),triton.cdiv(n,32))](base.codes.view(torch.uint8),base.scales.view(torch.uint8),
            delta,destination.codes.view(torch.uint8),destination.scales.view(torch.uint8),n,m,float(scale),
            enable_fp_fusion=False,num_warps=4)
    else:raise ValueError('Unexpected native weight format')


@torch.no_grad()
@canonical_fp32_merge()
def merge_into(base,a,b,scale,destination,codec=None,block_rows=256):
    validate_merge(base,a,b,scale,destination,block_rows)
    if (codec is not None and type(codec) is not NativeCodec) or not fast_merge_eligible(base,a,b,destination):
        return reference_merge_into(base,a,b,scale,destination,codec,block_rows)
    if base.scales.dtype!=torch.float8_e8m0fnu:
        raise ValueError('Fused PTQ requires native UE8M0 scales')
    if base.codes.dtype!=(torch.int8 if base.kind=='mxfp4' else torch.float8_e4m3fn):
        raise ValueError('Fused PTQ requires native release codes')
    if a.shape[1]!=base.shape[1] or b.shape!=(base.shape[0],a.shape[0]):raise ValueError('Invalid factors')
    if block_rows%32 or torch.backends.cuda.matmul.allow_tf32:raise ValueError('Canonical FP32 merge required')
    if base.codes.data_ptr()==destination.codes.data_ptr():raise ValueError('Immutable base cannot alias output')
    # Casting once changes no operand bits; each BA call keeps its original
    # 256-row geometry and K reduction, with TF32 disabled.
    with torch.autocast(device_type=a.device.type,enabled=False):
        af,bf=a.float(),b.float()
        for begin in range(0,base.shape[0],block_rows):
            end=min(begin+block_rows,base.shape[0])
            delta=torch.mm(bf[begin:end],af)
            sb,se=(begin,end) if base.kind=='mxfp4' else (begin//32,end//32)
            local=type(base)(base.codes[begin:end],base.scales[sb:se],base.kind,(end-begin,base.shape[1]))
            dest=type(base)(destination.codes[begin:end],destination.scales[sb:se],base.kind,local.shape)
            fused_encode(local,delta,scale,dest)
