// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WebGPU (WGSL) compute shaders for the fused recurrence / LM-head ops (#1464). Real GPU kernels —
// mirror the HIP/CUDA/OpenCL/MSL/GLSL kernels and the CpuEngine math exactly. Int params come in
// via a uniform struct bound after the storage buffers. Forward only — the differentiable backward
// runs through the CpuEngine tape (the engine override is forward-only).

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

internal static class WebGpuRecurrenceKernels
{
    public const string GlaScan = @"
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Vd: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<f32>;
struct P { batch: i32, seqLen: i32, modelDim: i32, numHeads: i32, headDim: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let B = p.batch; let SL = p.seqLen; let MD = p.modelDim; let NH = p.numHeads; let HD = p.headDim;
    if (gid >= B*NH*HD) { return; }
    let di = gid % HD; let h = (gid/HD) % NH; let b = gid/(HD*NH); let hOff = h*HD;
    var Srow: array<f32, 256>;
    for (var ki: i32 = 0; ki < HD; ki = ki+1) { Srow[ki] = 0.0; }
    for (var t: i32 = 0; t < SL; t = t+1) {
        let baseOff = (b*SL+t)*MD + hOff;
        let g = G[(b*SL+t)*NH + h];
        let vd = Vd[baseOff+di];
        var o: f32 = 0.0;
        for (var ki: i32 = 0; ki < HD; ki = ki+1) { let s = g*Srow[ki] + vd*K[baseOff+ki]; Srow[ki] = s; o = o + s*Q[baseOff+ki]; }
        outp[baseOff+di] = o;
    }
}";

    public const string XLstmScan = @"
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Vd: array<f32>;
@group(0) @binding(3) var<storage, read> Ig: array<f32>;
@group(0) @binding(4) var<storage, read> Fg: array<f32>;
@group(0) @binding(5) var<storage, read> Og: array<f32>;
@group(0) @binding(6) var<storage, read_write> outp: array<f32>;
struct P { batch: i32, seqLen: i32, modelDim: i32, numHeads: i32, headDim: i32 };
@group(0) @binding(7) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let B = p.batch; let SL = p.seqLen; let MD = p.modelDim; let NH = p.numHeads; let HD = p.headDim;
    if (gid >= B*NH) { return; }
    let h = gid % NH; let b = gid / NH; let hOff = h*HD; let hh = HD*HD;
    let kappa = 1.0/sqrt(f32(HD));
    var C: array<f32, 4096>;
    var n: array<f32, 64>;
    for (var i: i32 = 0; i < hh; i = i+1) { C[i] = 0.0; }
    for (var i: i32 = 0; i < HD; i = i+1) { n[i] = 0.0; }
    var stab: f32 = 0.0;
    for (var t: i32 = 0; t < SL; t = t+1) {
        let baseOff = (b*SL+t)*MD + hOff; let gOff = (b*SL+t)*NH + h;
        var iv = Ig[gOff]; if (iv > 4.85e8) { iv = 4.85e8; }
        let f = Fg[gOff]; let o = Og[gOff];
        stab = max(f*stab, iv);
        for (var di: i32 = 0; di < HD; di = di+1) {
            n[di] = f*n[di] + iv*(K[baseOff+di]*kappa);
            let vv = Vd[baseOff+di]; let srow = di*HD;
            for (var ki: i32 = 0; ki < HD; ki = ki+1) { C[srow+ki] = f*C[srow+ki] + iv*vv*(K[baseOff+ki]*kappa); }
        }
        var nq: f32 = 0.0; for (var j: i32 = 0; j < HD; j = j+1) { nq = nq + n[j]*Q[baseOff+j]; }
        var nf = abs(nq); if (nf < 1.0) { nf = 1.0; } nf = nf + 1e-6*stab;
        for (var di: i32 = 0; di < HD; di = di+1) {
            let srow = di*HD; var num: f32 = 0.0;
            for (var ki: i32 = 0; ki < HD; ki = ki+1) { num = num + C[srow+ki]*Q[baseOff+ki]; }
            outp[baseOff+di] = o*num/nf;
        }
    }
}";

    public const string GatedDeltaScan = @"
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Vd: array<f32>;
@group(0) @binding(3) var<storage, read> A: array<f32>;
@group(0) @binding(4) var<storage, read> Bt: array<f32>;
@group(0) @binding(5) var<storage, read_write> outp: array<f32>;
struct P { batch: i32, seqLen: i32, modelDim: i32, numHeads: i32, headDim: i32, keyScaleBits: i32, decayFirst: i32 };
@group(0) @binding(6) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let B = p.batch; let SL = p.seqLen; let MD = p.modelDim; let NH = p.numHeads; let HD = p.headDim;
    if (gid >= B*NH*HD) { return; }
    let di = gid % HD; let h = (gid/HD) % NH; let b = gid/(HD*NH); let hOff = h*HD;
    let kappa = bitcast<f32>(p.keyScaleBits);
    var Srow: array<f32, 256>;
    for (var ki: i32 = 0; ki < HD; ki = ki+1) { Srow[ki] = 0.0; }
    for (var t: i32 = 0; t < SL; t = t+1) {
        let baseOff = (b*SL+t)*MD + hOff; let gIdx = (b*SL+t)*NH + h;
        let a = A[gIdx]; let bet = Bt[gIdx];
        var sK: f32 = 0.0; for (var ki: i32 = 0; ki < HD; ki = ki+1) { sK = sK + Srow[ki]*(K[baseOff+ki]*kappa); }
        let bd = bet*(Vd[baseOff+di] - select(1.0, a, p.decayFirst != 0)*sK);
        for (var ki: i32 = 0; ki < HD; ki = ki+1) { Srow[ki] = a*Srow[ki] + bd*(K[baseOff+ki]*kappa); }
        var o: f32 = 0.0; for (var ki: i32 = 0; ki < HD; ki = ki+1) { o = o + Srow[ki]*Q[baseOff+ki]; }
        outp[baseOff+di] = o;
    }
}";

    public const string RgLruScan = @"
@group(0) @binding(0) var<storage, read> Vd: array<f32>;
@group(0) @binding(1) var<storage, read> R: array<f32>;
@group(0) @binding(2) var<storage, read> Ig: array<f32>;
@group(0) @binding(3) var<storage, read> decayb: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<f32>;
struct P { batch: i32, seqLen: i32, recDim: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let B = p.batch; let SL = p.seqLen; let RD = p.recDim;
    if (gid >= B*RD) { return; }
    let c = gid % RD; let b = gid / RD;
    let base = 1.0/(1.0+exp(decayb[c]));
    var h: f32 = 0.0;
    for (var t: i32 = 0; t < SL; t = t+1) {
        let off = (b*SL+t)*RD + c;
        let a = R[off]*base; let om = 1.0 - a*a;
        var s: f32 = 0.0; if (om > 0.0) { s = sqrt(om); }
        h = a*h + s*(Ig[off]*Vd[off]); outp[off] = h;
    }
}";

    public const string Rwkv4Wkv = @"
@group(0) @binding(0) var<storage, read> R: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Vd: array<f32>;
@group(0) @binding(3) var<storage, read> timeDecay: array<f32>;
@group(0) @binding(4) var<storage, read> timeFirst: array<f32>;
@group(0) @binding(5) var<storage, read_write> outp: array<f32>;
struct P { batch: i32, seqLen: i32, modelDim: i32 };
@group(0) @binding(6) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let B = p.batch; let SL = p.seqLen; let MD = p.modelDim;
    if (gid >= B*MD) { return; }
    let c = gid % MD; let b = gid / MD;
    let w = -exp(timeDecay[c]); let u = timeFirst[c];
    var aa: f32 = 0.0; var bb: f32 = 0.0; var pp: f32 = -1.0e38;
    for (var t: i32 = 0; t < SL; t = t+1) {
        let off = (b*SL+t)*MD + c; let k = K[off]; let v = Vd[off];
        let ww = u+k; let q = max(pp, ww); let e1 = exp(pp-q); let e2 = exp(ww-q);
        let wkv = (e1*aa + e2*v)/(e1*bb + e2);
        outp[off] = (1.0/(1.0+exp(-R[off])))*wkv;
        let ww2 = pp+w; let q2 = max(ww2, k); let e1b = exp(ww2-q2); let e2b = exp(k-q2);
        aa = e1b*aa + e2b*v; bb = e1b*bb + e2b; pp = q2;
    }
}";

    public const string MambaScan = @"
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read> aLog: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read> Ct: array<f32>;
@group(0) @binding(5) var<storage, read> Dt: array<f32>;
@group(0) @binding(6) var<storage, read_write> outp: array<f32>;
struct P { batch: i32, seqLen: i32, innerDim: i32, stateDim: i32 };
@group(0) @binding(7) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let B = p.batch; let SL = p.seqLen; let ID = p.innerDim; let SD = p.stateDim;
    if (gid >= B*ID) { return; }
    let di = gid % ID; let b = gid / ID; let hrow = di*SD;
    var negA: array<f32, 256>; var h: array<f32, 256>;
    for (var n: i32 = 0; n < SD; n = n+1) { negA[n] = -exp(aLog[hrow+n]); h[n] = 0.0; }
    for (var t: i32 = 0; t < SL; t = t+1) {
        let baseID = (b*SL+t)*ID; let baseSD = (b*SL+t)*SD;
        let dt = delta[baseID+di]; let xv = X[baseID+di]; var y: f32 = 0.0;
        for (var n: i32 = 0; n < SD; n = n+1) { let aBar = exp(dt*negA[n]); let hv = aBar*h[n] + dt*Bt[baseSD+n]*xv; h[n] = hv; y = y + Ct[baseSD+n]*hv; }
        outp[baseID+di] = y + Dt[di]*xv;
    }
}";

    public const string ComplexDiagonalSsmScan = @"
@group(0) @binding(0) var<storage, read> X: array<f32>;
// Real and imaginary halves packed per map (Apk = Ar|Ai, Bpk = Br|Bi, Cpk = Cr|Ci): 6 storage buffers, within WebGPU's 8.
@group(0) @binding(1) var<storage, read> Apk: array<f32>;
@group(0) @binding(2) var<storage, read> Bpk: array<f32>;
@group(0) @binding(3) var<storage, read> Cpk: array<f32>;
@group(0) @binding(4) var<storage, read> D: array<f32>;
@group(0) @binding(5) var<storage, read_write> outp: array<f32>;
struct P { batch:i32, time:i32, groups:i32, width:i32, state:i32 };
@group(0) @binding(6) var<uniform> p:P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    let gid=i32(id.x); let G=p.groups; let T=p.time; let W=p.width; let S=p.state;
    if(gid>=p.batch*G){return;} let b=gid/G; let g=gid%G; var hr:array<f32,256>;var hi:array<f32,256>;
    for(var n:i32=0;n<S;n=n+1){hr[n]=0.0;hi[n]=0.0;}
    for(var t:i32=0;t<T;t=t+1){let xb=((b*T+t)*G+g)*W;
        for(var n:i32=0;n<S;n=n+1){let a=g*S+n;let bm=(g*S+n)*W;let orr=hr[n];let oi=hi[n];var nr=Apk[a]*orr-Apk[p.groups*p.state+a]*oi;var ni=Apk[a]*oi+Apk[p.groups*p.state+a]*orr;
            for(var w:i32=0;w<W;w=w+1){let xv=X[xb+w];nr=nr+Bpk[bm+w]*xv;ni=ni+Bpk[p.groups*p.state*p.width+bm+w]*xv;}hr[n]=nr;hi[n]=ni;}
        for(var w:i32=0;w<W;w=w+1){let cm=(g*W+w)*S;var y=D[g*W+w]*X[xb+w];for(var n:i32=0;n<S;n=n+1){y=y+Cpk[cm+n]*hr[n]-Cpk[p.groups*p.width*p.state+cm+n]*hi[n];}outp[xb+w]=y;}
    }
}";

    public const string MesaScan = @"
@group(0) @binding(0) var<storage,read> Q:array<f32>;
@group(0) @binding(1) var<storage,read> K:array<f32>;
@group(0) @binding(2) var<storage,read> V:array<f32>;
@group(0) @binding(3) var<storage,read> W0:array<f32>;
@group(0) @binding(4) var<storage,read> regularization:array<f32>;
@group(0) @binding(5) var<storage,read_write> output:array<f32>;
@group(0) @binding(6) var<storage,read_write> workW:array<f32>;
@group(0) @binding(7) var<storage,read_write> covariance:array<f32>;
struct P { batch:i32,time:i32,model:i32,heads:i32,headDim:i32 };
@group(0) @binding(8) var<uniform> p:P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let bh=i32(id.x);let D=p.headDim;if(bh>=p.batch*p.heads||D>32){return;}
 let b=bh/p.heads;let h=bh%p.heads;let matrix=D*D;let base=bh*matrix;let w0Base=h*matrix;
 let invLambda=1.0/regularization[0];
 for(var i:i32=0;i<matrix;i=i+1){workW[base+i]=W0[w0Base+i];covariance[base+i]=0.0;}
 for(var i:i32=0;i<D;i=i+1){covariance[base+i*D+i]=invLambda;}
 var pk:array<f32,32>;var error:array<f32,32>;var row:array<f32,32>;
 for(var t:i32=0;t<p.time;t=t+1){let vb=(b*p.time+t)*p.model+h*D;
  for(var i:i32=0;i<D;i=i+1){var s:f32=0.0;for(var j:i32=0;j<D;j=j+1){s=s+covariance[base+i*D+j]*K[vb+j];}pk[i]=s;}
  var denom:f32=1.0;for(var i:i32=0;i<D;i=i+1){denom=denom+K[vb+i]*pk[i];}
  for(var i:i32=0;i<D;i=i+1){for(var j:i32=0;j<D;j=j+1){covariance[base+i*D+j]=covariance[base+i*D+j]-pk[i]*pk[j]/denom;}}
  for(var i:i32=0;i<D;i=i+1){var s:f32=0.0;for(var j:i32=0;j<D;j=j+1){s=s+workW[base+i*D+j]*K[vb+j];}error[i]=s-V[vb+i];}
  for(var j:i32=0;j<D;j=j+1){var s:f32=0.0;for(var i:i32=0;i<D;i=i+1){s=s+K[vb+i]*covariance[base+i*D+j];}row[j]=s;}
  for(var i:i32=0;i<D;i=i+1){for(var j:i32=0;j<D;j=j+1){workW[base+i*D+j]=workW[base+i*D+j]-error[i]*row[j];}}
  for(var i:i32=0;i<D;i=i+1){var s:f32=0.0;for(var j:i32=0;j<D;j=j+1){s=s+workW[base+i*D+j]*Q[vb+j];}output[vb+i]=s;}
 }
}";

    public const string RoutedDiagonalSsmScan = @"
@group(0) @binding(0) var<storage,read> X:array<f32>;@group(0) @binding(1) var<storage,read> mask:array<f32>;
@group(0) @binding(2) var<storage,read> A:array<f32>;@group(0) @binding(3) var<storage,read> B:array<f32>;
@group(0) @binding(4) var<storage,read> C:array<f32>;@group(0) @binding(5) var<storage,read> D:array<f32>;
@group(0) @binding(6) var<storage,read_write> output:array<f32>;@group(0) @binding(7) var<storage,read_write> hState:array<f32>;
struct P{batch:i32,time:i32,model:i32,experts:i32,state:i32};@group(0) @binding(8) var<uniform> p:P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>){let be=i32(id.x);if(be>=p.batch*p.experts){return;}let b=be/p.experts;let e=be%p.experts;let hb=be*p.state;
 for(var s:i32=0;s<p.state;s=s+1){hState[hb+s]=0.0;}for(var t:i32=0;t<p.time;t=t+1){let xb=(b*p.time+t)*p.model;let mi=(b*p.time+t)*p.experts+e;let isActive=mask[mi];
  for(var s:i32=0;s<p.state;s=s+1){var next=A[e*p.state+s]*hState[hb+s];let bb=(e*p.state+s)*p.model;for(var d:i32=0;d<p.model;d=d+1){next=next+B[bb+d]*X[xb+d];}hState[hb+s]=isActive*next;}
  let yb=((b*p.time+t)*p.experts+e)*p.model;for(var d:i32=0;d<p.model;d=d+1){var y=D[e*p.model+d]*X[xb+d];let cb=(e*p.model+d)*p.state;for(var s:i32=0;s<p.state;s=s+1){y=y+C[cb+s]*hState[hb+s];}output[yb+d]=isActive*y;}}
}";

    public const string Mamba2Ssd = @"
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read> aLog: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read> Ct: array<f32>;
@group(0) @binding(5) var<storage, read> Dt: array<f32>;
@group(0) @binding(6) var<storage, read_write> outp: array<f32>;
struct P { batch: i32, seqLen: i32, innerDim: i32, numHeads: i32, headDim: i32, sd: i32 };
@group(0) @binding(7) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let B = p.batch; let SL = p.seqLen; let ID = p.innerDim; let NH = p.numHeads; let HD = p.headDim; let SD = p.sd;
    if (gid >= B*ID) { return; }
    let flatD = gid % ID; let b = gid / ID; let hi = flatD / HD;
    let negA = -exp(aLog[hi]); let dv = Dt[hi];
    var h: array<f32, 256>;
    for (var n: i32 = 0; n < SD; n = n+1) { h[n] = 0.0; }
    for (var t: i32 = 0; t < SL; t = t+1) {
        let btInner = (b*SL+t)*ID; let btState = (b*SL+t)*SD; let btHead = (b*SL+t)*NH;
        let dt = delta[btHead+hi]; let aBar = exp(dt*negA); let xv = X[btInner+flatD]; var y: f32 = 0.0;
        for (var n: i32 = 0; n < SD; n = n+1) { let hNew = aBar*h[n] + dt*Bt[btState+n]*xv; h[n] = hNew; y = y + Ct[btState+n]*hNew; }
        outp[btInner+flatD] = y + dv*xv;
    }
}";

    public const string FusedCeIndex = @"
@group(0) @binding(0) var<storage, read> hidden: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> targetIds: array<f32>;
@group(0) @binding(4) var<storage, read_write> rowLoss: array<f32>;
struct P { N: i32, d: i32, vocab: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let r = i32(gid3.x);
    let NN = p.N; let D = p.d; let VC = p.vocab;
    if (r >= NN) { return; }
    let hRow = r*D; let id = i32(targetIds[r] + 0.5);
    var mx: f32 = -1.0e38; var logitTarget: f32 = 0.0;
    for (var vv: i32 = 0; vv < VC; vv = vv+1) { var s = bias[vv]; for (var j: i32 = 0; j < D; j = j+1) { s = s + hidden[hRow+j]*weight[j*VC+vv]; } if (s > mx) { mx = s; } if (vv == id) { logitTarget = s; } }
    var sumExp: f32 = 0.0;
    for (var vv: i32 = 0; vv < VC; vv = vv+1) { var s = bias[vv]; for (var j: i32 = 0; j < D; j = j+1) { s = s + hidden[hRow+j]*weight[j*VC+vv]; } sumExp = sumExp + exp(s - mx); }
    rowLoss[r] = (mx + log(sumExp)) - logitTarget;
}";

    public const string FusedCeDense = @"
@group(0) @binding(0) var<storage, read> hidden: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> tgt: array<f32>;
@group(0) @binding(4) var<storage, read_write> rowLoss: array<f32>;
struct P { N: i32, d: i32, vocab: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let r = i32(gid3.x);
    let NN = p.N; let D = p.d; let VC = p.vocab;
    if (r >= NN) { return; }
    let hRow = r*D; let tRow = r*VC;
    var mx: f32 = -1.0e38;
    for (var vv: i32 = 0; vv < VC; vv = vv+1) { var s = bias[vv]; for (var j: i32 = 0; j < D; j = j+1) { s = s + hidden[hRow+j]*weight[j*VC+vv]; } if (s > mx) { mx = s; } }
    var sumExp: f32 = 0.0;
    for (var vv: i32 = 0; vv < VC; vv = vv+1) { var s = bias[vv]; for (var j: i32 = 0; j < D; j = j+1) { s = s + hidden[hRow+j]*weight[j*VC+vv]; } sumExp = sumExp + exp(s - mx); }
    let lse = mx + log(sumExp); var rl: f32 = 0.0;
    for (var vv: i32 = 0; vv < VC; vv = vv+1) { var s = bias[vv]; for (var j: i32 = 0; j < D; j = j+1) { s = s + hidden[hRow+j]*weight[j*VC+vv]; } rl = rl + tgt[tRow+vv]*(s - lse); }
    rowLoss[r] = -rl;
}";

    // GLA BPTT backward over key-column slices (the CUDA/HIP/OpenCL/Vulkan gla_scan_backward_slices): one
    // 256-invocation workgroup per (batch, head, slice of <= 8 columns); lane c = lid % 8 owns column slice*sw + c, row
    // group w = lid / 8 owns rows di = w + j*32, in registers. Pass 1 re-runs the forward scan saving the state entering
    // each chunk of `chunk` steps (Ckpt, B*H*nChunks*d^2); pass 2 walks chunks in reverse, recomputes the chunk's states
    // into Scratch (B*H*chunk*d^2) and reverse-sweeps it: O(sqrt(S)) state memory (GlaScanCheckpoint). Every reduction
    // runs in a fixed order through workgroup memory: dQ/dK sum a column over the row groups (stored directly), dV sums a
    // row over the slice's columns and dG everything (one partial per slice in dVp/dGp, slice-major, added in slice
    // order by GlaBackwardReduceSlices; with one slice they are dV and dG). No atomics (the bitcast-CAS kernel it
    // replaces serialized every row of a head on the same dQ[ki]/dK[ki]): deterministic, and every output element is
    // stored, so nothing needs zero-filling. 8 columns keep workgroup memory at 12.3 KB, under WebGPU's 16 KB default.
    internal const int GlaSliceColumns = 8;

    public const string GlaBackwardSlices = @"
@group(0) @binding(0) var<storage, read> dOut: array<f32>;
// QKpk = Q|K and GCS = G|Ckpt|Scratch, each packed: 8 storage buffers, WebGPU's guaranteed per-stage limit.
@group(0) @binding(1) var<storage, read> QKpk: array<f32>;
@group(0) @binding(2) var<storage, read> Vd: array<f32>;
@group(0) @binding(3) var<storage, read_write> GCS: array<f32>;
@group(0) @binding(4) var<storage, read_write> dQ: array<f32>;
@group(0) @binding(5) var<storage, read_write> dK: array<f32>;
@group(0) @binding(6) var<storage, read_write> dVp: array<f32>;
@group(0) @binding(7) var<storage, read_write> dGp: array<f32>;
struct P { batch: i32, seqLen: i32, modelDim: i32, numHeads: i32, headDim: i32, chunk: i32, nSlices: i32 };
@group(0) @binding(8) var<uniform> p: P;
const SL_THREADS: i32 = 256;
const SL_CW: i32 = 8;
const SL_W: i32 = 32;
const SL_EPT: i32 = 8;
var<workgroup> red: array<f32, 768>;
var<workgroup> gsum: array<f32, 8>;
var<workgroup> tile: array<f32, 2304>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let B = p.batch; let SL = p.seqLen; let MD = p.modelDim; let NH = p.numHeads; let HD = p.headDim; let CH = p.chunk;
    let NS = p.nSlices;
    let grp = i32(wid.x);
    let bh = grp / NS; let slice = grp % NS;
    if (bh >= B*NH) { return; }
    let b = bh / NH; let h = bh % NH;
    let tid = i32(lid.x);
    let c = tid % SL_CW; let w = tid / SL_CW;
    let sw = (HD + NS - 1) / NS;
    let k0 = slice * sw;
    let cols = min(sw, HD - k0);
    let ki = k0 + c;
    let own = c < cols;
    let hOff = h*HD; let hh = HD*HD; let nChunks = (SL + CH - 1) / CH;
    let kOff = B*SL*MD;
    let ckBase = B*SL*NH;
    let scBase = ckBase + B*NH*nChunks*hh;
    let nV = B*SL*MD; let nG = B*SL*NH;
    var S: array<f32, 8>;
    var dS: array<f32, 8>;
    for (var j: i32 = 0; j < SL_EPT; j = j+1) { S[j] = 0.0; dS[j] = 0.0; }
    if (own) {
        for (var t: i32 = 0; t < SL; t = t+1) {
            let baseOff = (b*SL+t)*MD + hOff;
            let g = GCS[(b*SL+t)*NH + h]; let kk = QKpk[kOff+baseOff+ki];
            let save = (t % CH) == 0;
            let ck = ckBase + (bh*nChunks + t/CH)*hh + ki;
            for (var j: i32 = 0; j < SL_EPT; j = j+1) {
                let di = w + j*SL_W; if (di >= HD) { break; }
                if (save) { GCS[ck + di*HD] = S[j]; }
                S[j] = g*S[j] + Vd[baseOff+di]*kk;
            }
        }
    }
    for (var cn: i32 = nChunks-1; cn >= 0; cn = cn-1) {
        let t0 = cn*CH; let t1 = min(SL, t0+CH);
        let ck = ckBase + (bh*nChunks + cn)*hh + ki;
        if (own) {
            for (var j: i32 = 0; j < SL_EPT; j = j+1) { let di = w + j*SL_W; if (di >= HD) { break; } S[j] = GCS[ck + di*HD]; }
            for (var t: i32 = t0; t < t1; t = t+1) {
                let baseOff = (b*SL+t)*MD + hOff;
                let g = GCS[(b*SL+t)*NH + h]; let kk = QKpk[kOff+baseOff+ki];
                let keep = t + 1 < t1;
                let sc = scBase + (bh*CH + (t-t0))*hh + ki;
                for (var j: i32 = 0; j < SL_EPT; j = j+1) {
                    let di = w + j*SL_W; if (di >= HD) { break; }
                    S[j] = g*S[j] + Vd[baseOff+di]*kk;
                    if (keep) { GCS[sc + di*HD] = S[j]; }
                }
            }
        }
        for (var t: i32 = t1-1; t >= t0; t = t-1) {
            let baseOff = (b*SL+t)*MD + hOff; let gOff = (b*SL+t)*NH + h;
            var dq: f32 = 0.0; var dk: f32 = 0.0; var pg: f32 = 0.0;
            if (own) {
                let g = GCS[gOff]; let qk = QKpk[baseOff+ki]; let kk = QKpk[kOff+baseOff+ki];
                var sp0: i32 = ck;
                if (t > t0) { sp0 = scBase + (bh*CH + (t-1-t0))*hh + ki; }
                for (var j: i32 = 0; j < SL_EPT; j = j+1) {
                    let di = w + j*SL_W; if (di >= HD) { break; }
                    let dO = dOut[baseOff+di]; let vd = Vd[baseOff+di];
                    dq = dq + dO*S[j];
                    let d = dS[j] + dO*qk;
                    let sp = GCS[sp0 + di*HD];
                    pg = pg + d*sp; dk = dk + d*vd;
                    tile[di*(SL_CW+1) + c] = d*kk;
                    S[j] = sp; dS[j] = d*g;
                }
            }
            red[tid] = dq; red[SL_THREADS + tid] = dk; red[2*SL_THREADS + tid] = pg;
            workgroupBarrier();
            if (tid < SL_CW) {
                var aq: f32 = 0.0; var ak: f32 = 0.0; var ag: f32 = 0.0;
                for (var r: i32 = 0; r < SL_W; r = r+1) {
                    aq = aq + red[r*SL_CW + tid]; ak = ak + red[SL_THREADS + r*SL_CW + tid]; ag = ag + red[2*SL_THREADS + r*SL_CW + tid];
                }
                if (tid < cols) { dQ[baseOff + k0 + tid] = aq; dK[baseOff + k0 + tid] = ak; }
                gsum[tid] = ag;
            }
            for (var r: i32 = tid; r < HD; r = r + SL_THREADS) {
                var acc: f32 = 0.0;
                for (var cc: i32 = 0; cc < cols; cc = cc+1) { acc = acc + tile[r*(SL_CW+1) + cc]; }
                dVp[slice*nV + baseOff + r] = acc;
            }
            workgroupBarrier();
            if (tid == 0) {
                var acc: f32 = 0.0;
                for (var cc: i32 = 0; cc < SL_CW; cc = cc+1) { acc = acc + gsum[cc]; }
                dGp[slice*nG + gOff] = acc;
            }
        }
    }
}";

    // Adds GlaBackwardSlices' per-slice dV / dG partials in slice order (deterministic).
    public const string GlaBackwardReduceSlices = @"
@group(0) @binding(0) var<storage, read> dVp: array<f32>;
@group(0) @binding(1) var<storage, read> dGp: array<f32>;
@group(0) @binding(2) var<storage, read_write> dV: array<f32>;
@group(0) @binding(3) var<storage, read_write> dG: array<f32>;
struct P { nV: i32, nG: i32, nSlices: i32 };
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    if (i < p.nV) {
        var acc: f32 = 0.0;
        for (var s: i32 = 0; s < p.nSlices; s = s+1) { acc = acc + dVp[s*p.nV + i]; }
        dV[i] = acc;
    } else if (i < p.nV + p.nG) {
        let j = i - p.nV;
        var acc: f32 = 0.0;
        for (var s: i32 = 0; s < p.nSlices; s = s+1) { acc = acc + dGp[s*p.nG + j]; }
        dG[j] = acc;
    }
}";

    // Channels-last causal depthwise conv (ICausalDepthwiseConvBackend): x, y, dy, dx are [rows, seqLen, C]; w, dw
    // are [K, C]; tap j reads j steps back. Every output element is written and nothing is atomic: deterministic.
    public const string CausalConvForward = @"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
struct P { rows: i32, seqLen: i32, channels: i32, taps: i32 };
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let idx = i32(gid3.x);
    let SL = p.seqLen; let C = p.channels; let K = p.taps;
    if (idx >= p.rows*SL*C) { return; }
    let c = idx % C; let t = (idx / C) % SL;
    let maxJ = min(K - 1, t);
    var acc: f32 = 0.0;
    for (var j: i32 = 0; j <= maxJ; j = j+1) { acc = acc + w[j*C + c] * x[idx - j*C]; }
    y[idx] = acc;
}";

    public const string CausalConvBackwardInput = @"
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
struct P { rows: i32, seqLen: i32, channels: i32, taps: i32 };
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let idx = i32(gid3.x);
    let SL = p.seqLen; let C = p.channels; let K = p.taps;
    if (idx >= p.rows*SL*C) { return; }
    let c = idx % C; let t = (idx / C) % SL;
    let maxJ = min(K - 1, SL - 1 - t);
    var acc: f32 = 0.0;
    for (var j: i32 = 0; j <= maxJ; j = j+1) { acc = acc + w[j*C + c] * dy[idx + j*C]; }
    dx[idx] = acc;
}";

    // One invocation per (tap j, channel c), summing every row and step in ascending order.
    public const string CausalConvBackwardKernel = @"
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dw: array<f32>;
struct P { rows: i32, seqLen: i32, channels: i32, taps: i32 };
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let jc = i32(gid3.x);
    let SL = p.seqLen; let C = p.channels; let K = p.taps;
    if (jc >= K*C) { return; }
    let j = jc / C; let c = jc % C;
    var acc: f32 = 0.0;
    for (var r: i32 = 0; r < p.rows; r = r+1) {
        let rowBase = r*SL*C;
        for (var t: i32 = j; t < SL; t = t+1) { acc = acc + dy[rowBase + t*C + c] * x[rowBase + (t-j)*C + c]; }
    }
    dw[jc] = acc;
}";

    // The checkpointed, deterministic backward (GatedDeltaNetCheckpoint): one workgroup per (batch, head) saves the state
    // entering every chunk, recomputes one chunk at a time and runs BPTT over it, summing dQ, dK, dA and dB over the
    // state rows in ascending order behind storage barriers. Every output element is written. QKpk = Q|K,
    // Work = A|B|per-head workspace and dAB = dA|dB keep it within WebGPU's guaranteed 8 storage bindings.
    public const string GatedDeltaBackwardCheckpointed = @"
@group(0) @binding(0) var<storage, read> dOut: array<f32>;
@group(0) @binding(1) var<storage, read> QKpk: array<f32>;
@group(0) @binding(2) var<storage, read> Vd: array<f32>;
@group(0) @binding(3) var<storage, read_write> Work: array<f32>;
@group(0) @binding(4) var<storage, read_write> dQ: array<f32>;
@group(0) @binding(5) var<storage, read_write> dK: array<f32>;
@group(0) @binding(6) var<storage, read_write> dV: array<f32>;
@group(0) @binding(7) var<storage, read_write> dAB: array<f32>;
struct P { batch: i32, seqLen: i32, modelDim: i32, numHeads: i32, headDim: i32, chunk: i32, headStride: i32, keyScaleBits: i32, decayFirst: i32 };
@group(0) @binding(8) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = i32(wid.x + wid.y * nwg.x);
    let B = p.batch; let SL = p.seqLen; let MD = p.modelDim; let NH = p.numHeads; let HD = p.headDim; let CH = p.chunk;
    if (bh >= B*NH) { return; }
    let tid = i32(lid.x); let nt = 256;
    let h = bh % NH; let b = bh / NH; let hOff = h*HD; let hh = HD*HD;
    let qkCount = B*SL*MD; let gCount = B*SL*NH;
    let nChunks = (SL + CH - 1) / CH;
    let ck = 2*gCount + bh*p.headStride;
    let sc = ck + nChunks*hh;
    let dsb = sc + CH*hh;
    let part = dsb + hh;
    let kappa = bitcast<f32>(p.keyScaleBits);
    let df = p.decayFirst != 0;
    let tLast = (nChunks - 1) * CH;
    var R: array<f32, 256>;

    for (var di: i32 = tid; di < HD; di = di + nt) {
        let rowOff = di*HD;
        for (var ki: i32 = 0; ki < HD; ki = ki+1) { R[ki] = 0.0; Work[dsb + rowOff + ki] = 0.0; }
        var t: i32 = 0;
        loop {
            if (t % CH == 0) { let dst = ck + (t / CH)*hh + rowOff; for (var ki: i32 = 0; ki < HD; ki = ki+1) { Work[dst + ki] = R[ki]; } }
            if (t == tLast) { break; }
            let baseOff = (b*SL + t)*MD + hOff; let gIdx = (b*SL + t)*NH + h;
            let a = Work[gIdx]; let bet = Work[gCount + gIdx];
            var sK: f32 = 0.0;
            for (var ki: i32 = 0; ki < HD; ki = ki+1) { sK = sK + R[ki]*(QKpk[qkCount + baseOff + ki]*kappa); }
            let bd = bet*(Vd[baseOff + di] - select(1.0, a, df)*sK);
            for (var ki: i32 = 0; ki < HD; ki = ki+1) { R[ki] = a*R[ki] + bd*(QKpk[qkCount + baseOff + ki]*kappa); }
            t = t + 1;
        }
    }

    for (var c: i32 = nChunks - 1; c >= 0; c = c-1) {
        let t0 = c*CH;
        let clen = min(SL - t0, CH);
        let ckc = ck + c*hh;
        for (var di: i32 = tid; di < HD; di = di + nt) {
            let rowOff = di*HD;
            for (var ki: i32 = 0; ki < HD; ki = ki+1) { R[ki] = Work[ckc + rowOff + ki]; }
            for (var lt: i32 = 0; lt < clen; lt = lt+1) {
                let t = t0 + lt;
                let baseOff = (b*SL + t)*MD + hOff; let gIdx = (b*SL + t)*NH + h;
                let a = Work[gIdx]; let bet = Work[gCount + gIdx];
                var sK: f32 = 0.0;
                for (var ki: i32 = 0; ki < HD; ki = ki+1) { sK = sK + R[ki]*(QKpk[qkCount + baseOff + ki]*kappa); }
                let bd = bet*(Vd[baseOff + di] - select(1.0, a, df)*sK);
                let dst = sc + lt*hh + rowOff;
                for (var ki: i32 = 0; ki < HD; ki = ki+1) { let s = a*R[ki] + bd*(QKpk[qkCount + baseOff + ki]*kappa); R[ki] = s; Work[dst + ki] = s; }
            }
        }
        storageBarrier();

        for (var e: i32 = tid; e < clen*HD; e = e + nt) {
            let lt = e / HD; let ki = e % HD;
            let base0 = (b*SL + t0 + lt)*MD + hOff;
            let st = sc + lt*hh;
            var acc: f32 = 0.0;
            for (var di: i32 = 0; di < HD; di = di+1) { acc = acc + dOut[base0 + di]*Work[st + di*HD + ki]; }
            dQ[base0 + ki] = acc;
        }
        storageBarrier();

        for (var di: i32 = tid; di < HD; di = di + nt) {
            let rowOff = di*HD;
            for (var ki: i32 = 0; ki < HD; ki = ki+1) { R[ki] = Work[dsb + rowOff + ki]; }
            for (var lt: i32 = clen - 1; lt >= 0; lt = lt-1) {
                let t = t0 + lt;
                let baseOff = (b*SL + t)*MD + hOff; let gIdx = (b*SL + t)*NH + h;
                let a = Work[gIdx]; let bet = Work[gCount + gIdx];
                let pa = select(1.0, a, df);
                var sp: i32 = ckc + rowOff;
                if (lt > 0) { sp = sc + (lt - 1)*hh + rowOff; }
                let kOut = sc + lt*hh + rowOff;
                var sK: f32 = 0.0;
                for (var ki: i32 = 0; ki < HD; ki = ki+1) { sK = sK + Work[sp + ki]*(QKpk[qkCount + baseOff + ki]*kappa); }
                let delta = Vd[baseOff + di] - pa*sK;
                let dOutVal = dOut[baseOff + di];
                for (var ki: i32 = 0; ki < HD; ki = ki+1) { R[ki] = R[ki] + dOutVal*QKpk[baseOff + ki]; }
                var dA_acc: f32 = 0.0; var dB_acc: f32 = 0.0; var dDelta: f32 = 0.0;
                for (var ki: i32 = 0; ki < HD; ki = ki+1) {
                    let kScaled = QKpk[qkCount + baseOff + ki]*kappa;
                    dA_acc = dA_acc + R[ki]*Work[sp + ki];
                    dB_acc = dB_acc + R[ki]*delta*kScaled;
                    dDelta = dDelta + R[ki]*bet*kScaled;
                }
                if (df) { dA_acc = dA_acc - dDelta*sK; }
                dV[baseOff + di] = dDelta;
                Work[part + (2*lt)*HD + di] = dA_acc;
                Work[part + (2*lt + 1)*HD + di] = dB_acc;
                let dSk = -dDelta;
                for (var ki: i32 = 0; ki < HD; ki = ki+1) {
                    let dSt = R[ki];
                    let kScaled = QKpk[qkCount + baseOff + ki]*kappa;
                    Work[kOut + ki] = (dSt*(bet*delta) + dSk*pa*Work[sp + ki])*kappa;
                    R[ki] = dSt*a + dSk*pa*kScaled;
                }
            }
            for (var ki: i32 = 0; ki < HD; ki = ki+1) { Work[dsb + rowOff + ki] = R[ki]; }
        }
        storageBarrier();

        for (var e: i32 = tid; e < clen*HD; e = e + nt) {
            let lt = e / HD; let ki = e % HD;
            let base0 = (b*SL + t0 + lt)*MD + hOff;
            let pk = sc + lt*hh;
            var acc: f32 = 0.0;
            for (var di: i32 = 0; di < HD; di = di+1) { acc = acc + Work[pk + di*HD + ki]; }
            dK[base0 + ki] = acc;
        }
        for (var lt: i32 = tid; lt < clen; lt = lt + nt) {
            let gIdx = (b*SL + t0 + lt)*NH + h;
            var sa: f32 = 0.0; var sb: f32 = 0.0;
            for (var di: i32 = 0; di < HD; di = di+1) { sa = sa + Work[part + (2*lt)*HD + di]; sb = sb + Work[part + (2*lt + 1)*HD + di]; }
            dAB[gIdx] = sa;
            dAB[gCount + gIdx] = sb;
        }
        storageBarrier();
    }
}";

    // Sparse routing & codebook primitives (ISparseRoutingBackend): <= 4 storage bindings, zero atomics, deterministic.
    public const string GatherRowValuesForward = @"
@group(0) @binding(0) var<storage, read> valBuf: array<f32>;
@group(0) @binding(1) var<storage, read> idxBuf: array<i32>;
@group(0) @binding(2) var<storage, read_write> outBuf: array<f32>;
struct P { rows: i32, cols: i32, k: i32 };
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let R = p.rows; let C = p.cols; let K = p.k;
    if (gid >= R * K) { return; }
    let r = gid / K;
    let col = idxBuf[gid];
    if (col >= 0 && col < C) {
        outBuf[gid] = valBuf[r * C + col];
    } else {
        outBuf[gid] = 0.0;
    }
}";

    public const string GatherRowValuesBackward = @"
@group(0) @binding(0) var<storage, read> gradBuf: array<f32>;
@group(0) @binding(1) var<storage, read> idxBuf: array<i32>;
@group(0) @binding(2) var<storage, read_write> gradValBuf: array<f32>;
struct P { rows: i32, cols: i32, k: i32 };
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let R = p.rows; let C = p.cols; let K = p.k;
    if (gid >= R * C) { return; }
    let r = gid / C;
    let c = gid % C;
    let kBase = r * K;
    var acc: f32 = 0.0;
    for (var j: i32 = 0; j < K; j = j + 1) {
        if (idxBuf[kBase + j] == c) { acc = acc + gradBuf[kBase + j]; }
    }
    gradValBuf[gid] = acc;
}";

    public const string TopKWeightedRowMixForward = @"
@group(0) @binding(0) var<storage, read> tblBuf: array<f32>;
@group(0) @binding(1) var<storage, read> idxBuf: array<i32>;
@group(0) @binding(2) var<storage, read> wBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<f32>;
struct P { rows: i32, numEntries: i32, k: i32, channels: i32 };
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let R = p.rows; let G = p.numEntries; let K = p.k; let C = p.channels;
    if (gid >= R * C) { return; }
    let r = gid / C;
    let c = gid % C;
    let kBase = r * K;
    var acc: f32 = 0.0;
    for (var j: i32 = 0; j < K; j = j + 1) {
        let entry = idxBuf[kBase + j];
        if (entry >= 0 && entry < G) {
            acc = acc + wBuf[kBase + j] * tblBuf[entry * C + c];
        }
    }
    outBuf[gid] = acc;
}";

    public const string TopKWeightedRowMixBackwardWeights = @"
@group(0) @binding(0) var<storage, read> gradBuf: array<f32>;
@group(0) @binding(1) var<storage, read> tblBuf: array<f32>;
@group(0) @binding(2) var<storage, read> idxBuf: array<i32>;
@group(0) @binding(3) var<storage, read_write> gradWBuf: array<f32>;
struct P { rows: i32, numEntries: i32, k: i32, channels: i32 };
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    let R = p.rows; let G = p.numEntries; let K = p.k; let C = p.channels;
    if (gid >= R * K) { return; }
    let r = gid / K;
    let entry = idxBuf[gid];
    var acc: f32 = 0.0;
    if (entry >= 0 && entry < G) {
        let goBase = r * C;
        let tbBase = entry * C;
        for (var c: i32 = 0; c < C; c = c + 1) {
            acc = acc + gradBuf[goBase + c] * tblBuf[tbBase + c];
        }
    }
    gradWBuf[gid] = acc;
}";

    public const string SparseZeroInt32 = @"
@group(0) @binding(0) var<storage, read_write> buf: array<i32>;
struct P { offset: i32, count: i32 };
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    if (gid < p.count) {
        buf[u32(p.offset) + gid3.x] = 0;
    }
}";

    public const string TopKCsrTileCounts = @"
@group(0) @binding(0) var<storage, read> idxBuf: array<i32>;
@group(0) @binding(1) var<storage, read_write> csrBuf: array<i32>;
struct P { totalSlots: i32, numEntries: i32, numTiles: i32, offTile: i32 };
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let t = i32(gid3.x);
    let TS = p.totalSlots; let G = p.numEntries; let NT = p.numTiles;
    if (t >= NT || TS <= 0) { return; }
    let tileSpan = ((TS - 1) / NT) + 1;
    if (t > TS / tileSpan) { return; }
    let start = t * tileSpan;
    let rem = TS - start;
    var span = tileSpan;
    if (rem < span) { span = rem; }
    let end = start + span;
    let rowBase = u32(p.offTile) + u32(t) * u32(G);
    for (var s: i32 = start; s < end; s = s + 1) {
        let e = idxBuf[s];
        if (e >= 0 && e < G) {
            let idx = rowBase + u32(e);
            csrBuf[idx] = csrBuf[idx] + 1;
        }
    }
}";

    public const string TopKCsrEntryPrefix = @"
@group(0) @binding(0) var<storage, read_write> csrBuf: array<i32>;
struct P { numEntries: i32, numTiles: i32, offTile: i32 };
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let g = i32(gid3.x);
    let G = p.numEntries; let NT = p.numTiles;
    if (g >= G) { return; }
    var acc: i32 = 0;
    let uG = u32(G);
    let uOff = u32(p.offTile);
    for (var t: i32 = 0; t < NT; t = t + 1) {
        let idx = uOff + u32(t) * uG + gid3.x;
        let c = csrBuf[idx];
        csrBuf[idx] = acc;
        acc = acc + c;
    }
    csrBuf[gid3.x] = acc;
}";

    public const string TopKCsrChunkSums = @"
@group(0) @binding(0) var<storage, read_write> csrBuf: array<i32>;
struct P { numEntries: i32, offChunk: i32 };
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let cIdx = i32(gid3.x);
    if (cIdx >= 256) { return; }
    let G = p.numEntries;
    var acc: i32 = 0;
    if (G > 0) {
        let chunkSpan = ((G - 1) / 256) + 1;
        if (cIdx <= G / chunkSpan) {
            let start = cIdx * chunkSpan;
            let rem = G - start;
            var span = chunkSpan;
            if (rem < span) { span = rem; }
            let end = start + span;
            for (var g: i32 = start; g < end; g = g + 1) {
                let c = csrBuf[g];
                csrBuf[g] = acc;
                acc = acc + c;
            }
        }
    }
    csrBuf[u32(p.offChunk) + gid3.x] = acc;
}";

    public const string TopKCsrChunkFinalize = @"
@group(0) @binding(0) var<storage, read_write> csrBuf: array<i32>;
struct P { numEntries: i32, offChunk: i32 };
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let g = i32(gid3.x);
    let G = p.numEntries;
    let uOff = u32(p.offChunk);
    if (g > G) { return; }
    if (g == G) {
        var total: i32 = 0;
        for (var m: u32 = 0u; m < 256u; m = m + 1u) {
            total = total + csrBuf[uOff + m];
        }
        csrBuf[u32(G)] = total;
        return;
    }
    let chunkSpan = ((G - 1) / 256) + 1;
    let chunkIdx = g / chunkSpan;
    var baseOff: i32 = 0;
    for (var m: i32 = 0; m < chunkIdx; m = m + 1) {
        baseOff = baseOff + csrBuf[uOff + u32(m)];
    }
    csrBuf[gid3.x] = csrBuf[gid3.x] + baseOff;
}";

    public const string TopKCsrScatterSlots = @"
@group(0) @binding(0) var<storage, read> idxBuf: array<i32>;
@group(0) @binding(1) var<storage, read_write> csrBuf: array<i32>;
struct P { totalSlots: i32, numEntries: i32, numTiles: i32, offSorted: i32, offTile: i32 };
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let t = i32(gid3.x);
    let TS = p.totalSlots; let G = p.numEntries; let NT = p.numTiles;
    if (t >= NT || TS <= 0) { return; }
    let tileSpan = ((TS - 1) / NT) + 1;
    if (t > TS / tileSpan) { return; }
    let start = t * tileSpan;
    let rem = TS - start;
    var span = tileSpan;
    if (rem < span) { span = rem; }
    let end = start + span;
    let rowBase = u32(p.offTile) + u32(t) * u32(G);
    let uSorted = u32(p.offSorted);
    for (var s: i32 = start; s < end; s = s + 1) {
        let e = idxBuf[s];
        if (e >= 0 && e < G) {
            let tileIdx = rowBase + u32(e);
            let localOff = csrBuf[tileIdx];
            csrBuf[tileIdx] = localOff + 1;
            let pos = csrBuf[e] + localOff;
            csrBuf[uSorted + u32(pos)] = s;
        }
    }
}";

    public const string TopKWeightedRowMixBackwardTable = @"
@group(0) @binding(0) var<storage, read> gradBuf: array<f32>;
@group(0) @binding(1) var<storage, read> wBuf: array<f32>;
@group(0) @binding(2) var<storage, read> csrBuf: array<i32>;
@group(0) @binding(3) var<storage, read_write> gradTblBuf: array<f32>;
struct P { numEntries: i32, k: i32, channels: i32, offSorted: i32 };
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x;
    let uG = u32(p.numEntries);
    let uK = u32(p.k);
    let uC = u32(p.channels);
    let uSorted = u32(p.offSorted);
    if (gid >= uG * uC) { return; }
    let g = gid / uC;
    let c = gid % uC;
    let start = csrBuf[g];
    let end = csrBuf[g + 1u];
    var acc: f32 = 0.0;
    for (var idx: i32 = start; idx < end; idx = idx + 1) {
        let slot = u32(csrBuf[uSorted + u32(idx)]);
        let r = slot / uK;
        acc = acc + wBuf[slot] * gradBuf[r * uC + c];
    }
    gradTblBuf[gid] = acc;
}";

    public const string CountIndicesAccumulateInt32 = @"
@group(0) @binding(0) var<storage, read> idxBuf: array<i32>;
@group(0) @binding(1) var<storage, read_write> cntBuf: array<atomic<i32>>;
struct P { length: i32, numBins: i32, totalThreads: i32 };
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> s_counts: array<atomic<i32>, 256>;
@compute @workgroup_size(256) fn main(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>) {
    let tid = i32(lid3.x);
    let gid = i32(gid3.x);
    let B = p.numBins;
    let uLen = u32(p.length);
    let uStride = u32(p.totalThreads);
    atomicStore(&s_counts[lid3.x], 0);
    workgroupBarrier();
    if (B <= 256) {
        if (gid < p.totalThreads) {
            for (var i: u32 = gid3.x; i < uLen; i = i + uStride) {
                let bin = idxBuf[i];
                if (bin >= 0 && bin < B) {
                    atomicAdd(&s_counts[bin], 1);
                }
            }
        }
    } else {
        if (gid < p.totalThreads) {
            for (var i: u32 = gid3.x; i < uLen; i = i + uStride) {
                let bin = idxBuf[i];
                if (bin >= 0 && bin < B) {
                    atomicAdd(&cntBuf[bin], 1);
                }
            }
        }
    }
    workgroupBarrier();
    if (B <= 256 && tid < B) {
        let c = atomicLoad(&s_counts[lid3.x]);
        if (c != 0) {
            atomicAdd(&cntBuf[lid3.x], c);
        }
    }
}";

    public const string CountIndicesFinalizeFloat = @"
@group(0) @binding(0) var<storage, read_write> cntBuf: array<i32>;
struct P { numBins: i32 };
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    if (gid < p.numBins) {
        let c = cntBuf[gid3.x];
        cntBuf[gid3.x] = bitcast<i32>(f32(c));
    }
}";

    public const string MinMaxInitInt32 = @"
@group(0) @binding(0) var<storage, read_write> outBuf: array<i32>;
struct P { count: i32 };
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = i32(gid3.x);
    if (gid >= p.count) { return; }
    if (gid == 0) { outBuf[0] = 2147483647; }
    else if (gid == 1) { outBuf[1] = (-2147483647 - 1); }
}";

    public const string MinMaxReduceInt32 = @"
@group(0) @binding(0) var<storage, read> dataBuf: array<i32>;
@group(0) @binding(1) var<storage, read_write> outBuf: array<atomic<i32>>;
struct P { length: i32, totalThreads: i32 };
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> s_min: atomic<i32>;
var<workgroup> s_max: atomic<i32>;
@compute @workgroup_size(256) fn main(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>) {
    let tid = lid3.x;
    let gid = i32(gid3.x);
    if (tid == 0u) {
        atomicStore(&s_min, 2147483647);
        atomicStore(&s_max, (-2147483647 - 1));
    }
    workgroupBarrier();
    if (gid < p.totalThreads) {
        let uLen = u32(p.length);
        let uStride = u32(p.totalThreads);
        var lo: i32 = 2147483647;
        var hi: i32 = (-2147483647 - 1);
        var anyVal: i32 = 0;
        for (var i: u32 = gid3.x; i < uLen; i = i + uStride) {
            let v = dataBuf[i];
            if (v < lo) { lo = v; }
            if (v > hi) { hi = v; }
            anyVal = 1;
        }
        if (anyVal != 0) {
            atomicMin(&s_min, lo);
            atomicMax(&s_max, hi);
        }
    }
    workgroupBarrier();
    if (tid == 0u) {
        let bMin = atomicLoad(&s_min);
        let bMax = atomicLoad(&s_max);
        if (bMin <= bMax) {
            atomicMin(&outBuf[0], bMin);
            atomicMax(&outBuf[1], bMax);
        }
    }
}";
}
