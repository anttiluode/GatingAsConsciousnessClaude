// Give a stock Hugging Face ONNX decoder (e.g. onnx-community/Qwen2.5-0.5B-Instruct, the
// model Transformers.js loads) a surface on its attention, in the browser.
//
// The graph is edited at the protobuf level without decoding the weights: every field of the
// model is copied byte for byte except the node list, where for each attention layer l
//
//     scores_l --Softmax--> probs_l
// becomes
//     surface[l] --Gather--> s_l ;  scores_l + s_l --Softmax--> probs_l
//     probs_l[:, :, -1, :] --ReduceMean(heads)--> r_l ;  received = mean over l of r_l
//
// New graph input  surface  float [L, K]   (K = past length + new tokens)
// New graph output received float [K]      (attention of the newest token, mean over heads and layers)
//
// The attention Softmax nodes are found by op type; the patch refuses (with a message) when
// their number is not the number of layers, e.g. a graph with fused attention.

const te = new TextEncoder(), td = new TextDecoder();

// ---- protobuf reading ---------------------------------------------------------------------
function varint(b, p) {            // returns [value, newPos]; exact up to 2^53
  let v = 0, mul = 1, c;
  do { c = b[p++]; v += (c & 0x7f) * mul; mul *= 128; } while (c & 0x80);
  return [v, p];
}
function fields(b, start, end) {   // [{f, w, s, e, ds, de}] s..e = whole field, ds..de = payload
  const out = [];
  let p = start;
  while (p < end) {
    const s = p; let key; [key, p] = varint(b, p);
    const f = Math.floor(key / 8), w = key % 8;
    let ds = p, de;
    if (w === 0) { [, p] = varint(b, p); de = p; }
    else if (w === 1) { p += 8; de = p; }
    else if (w === 5) { p += 4; de = p; }
    else if (w === 2) { let len; [len, p] = varint(b, p); ds = p; p += len; de = p; }
    else throw new Error('unsupported wire type ' + w);
    out.push({ f, w, s, e: p, ds, de });
  }
  return out;
}
const str = (b, x) => td.decode(b.subarray(x.ds, x.de));

// ---- protobuf writing ---------------------------------------------------------------------
function encVarint(n) {
  const out = [];
  if (n < 0) { // int64 negative: two's complement over 10 bytes
    let lo = BigInt.asUintN(64, BigInt(n));
    while (lo >= 0x80n) { out.push(Number(lo & 0x7fn) | 0x80); lo >>= 7n; }
    out.push(Number(lo)); return Uint8Array.from(out);
  }
  while (n >= 128) { out.push((n % 128) | 0x80); n = Math.floor(n / 128); }
  out.push(n); return Uint8Array.from(out);
}
function cat(parts) {
  let n = 0; for (const p of parts) n += p.length;
  const o = new Uint8Array(n); let i = 0; for (const p of parts) { o.set(p, i); i += p.length; } return o;
}
const key = (f, w) => encVarint(f * 8 + w);
const fLen = (f, bytes) => cat([key(f, 2), encVarint(bytes.length), bytes]);
const fStr = (f, s) => fLen(f, te.encode(s));
const fInt = (f, n) => cat([key(f, 0), encVarint(n)]);

function attrInt(name, v) { return cat([fStr(1, name), fInt(3, v), fInt(20, 2)]); }       // type INT=2
function attrInts(name, vs) { return cat([fStr(1, name), ...vs.map(v => fInt(8, v)), fInt(20, 7)]); } // INTS=7
function node(op, inputs, outputs, name, attrs = []) {
  return cat([...inputs.map(s => fStr(1, s)), ...outputs.map(s => fStr(2, s)), fStr(3, name), fStr(4, op),
              ...attrs.map(a => fLen(5, a))]);
}
function tensorInt64(name, dims, values) {
  const raw = new Uint8Array(new BigInt64Array(values.map(BigInt)).buffer);
  return cat([...dims.map(d => fInt(1, d)), fInt(2, 7), fStr(8, name), fLen(9, raw)]);   // INT64=7
}
function tensorFloat(name, dims, values) {
  const raw = new Uint8Array(new Float32Array(values).buffer);
  return cat([...dims.map(d => fInt(1, d)), fInt(2, 1), fStr(8, name), fLen(9, raw)]);   // FLOAT=1
}
function valueInfo(name, elem, dims) {   // dims: numbers or strings (symbolic)
  const shape = cat(dims.map(d => fLen(1, typeof d === 'number' ? fInt(1, d) : fStr(2, d))));
  const tensorType = cat([fInt(1, elem), fLen(2, shape)]);
  return cat([fStr(1, name), fLen(2, fLen(1, tensorType))]);
}

// ---- the patch -------------------------------------------------------------------------------
// opts.neurons = { band: [layer indices], inter: I, hidden: D } additionally gives the E9 gates:
//   inputs  ffn_gain [B, I]   multiplies each feed-forward unit before down_proj, band layers
//           head_gain [B, D]  multiplies the attention output before o_proj (one value per head,
//                             repeated over that head's dimensions by the caller)
//   outputs ffn_act [B, I]    |unit activation| at the newest position
//           head_out [B, D]   attention output at the newest position (per-head norms: caller)
// down_proj is found as the matrix product whose constant weight is I x D (MatMul) or K=I, N=D
// (MatMulNBits); o_proj as the first D x D product after each layer's attention Softmax.
export function patchModel(bytes, nLayers, opts = {}) {
  const b = bytes;
  const top = fields(b, 0, b.length);
  const g = top.find(x => x.f === 7);
  if (!g) throw new Error('no graph in this ONNX file');
  let opset = 13;
  for (const x of top.filter(x => x.f === 8)) {
    const fs = fields(b, x.ds, x.de);
    const dom = fs.find(y => y.f === 1), ver = fs.find(y => y.f === 2);
    if ((!dom || str(b, dom) === '') && ver) opset = varint(b, ver.ds)[0];
  }
  const gf = fields(b, g.ds, g.de);
  const nodes = gf.filter(x => x.f === 1);
  const softmaxIdx = [];
  nodes.forEach((x, i) => {
    const nf = fields(b, x.ds, x.de);
    const op = nf.find(y => y.f === 4), dom = nf.find(y => y.f === 7);
    if (op && str(b, op) === 'Softmax' && (!dom || str(b, dom) === '')) softmaxIdx.push(i);
  });
  if (softmaxIdx.length !== nLayers) {
    const ops = new Set(nodes.map(x => { const nf = fields(b, x.ds, x.de); const o = nf.find(y => y.f === 4); return o ? str(b, o) : ''; }));
    const fused = [...ops].filter(o => /Attention/.test(o));
    throw new Error(`found ${softmaxIdx.length} Softmax nodes for ${nLayers} layers` +
      (fused.length ? ` (the graph uses fused attention: ${fused.join(', ')})` : '') + '; cannot place the surface');
  }
  const P = '_surface_';
  const nInfo = nodes.map(x => {
    const nf = fields(b, x.ds, x.de);
    const op = nf.find(y => y.f === 4), dom = nf.find(y => y.f === 7);
    const attrs = {};
    for (const a of nf.filter(y => y.f === 5)) {
      const af = fields(b, a.ds, a.de); const nm = af.find(y => y.f === 1), iv = af.find(y => y.f === 3);
      if (nm && iv) attrs[str(b, nm)] = varint(b, iv.ds)[0];
    }
    return { op: op ? str(b, op) : '', dom: dom ? str(b, dom) : '', ins: nf.filter(y => y.f === 1).map(y => str(b, y)), nf, attrs };
  });
  let downIdx = [], oIdx = [];
  const NE = opts.neurons;
  if (NE) {
    const dims = new Map();
    for (const x of gf.filter(x => x.f === 5)) {
      const tf = fields(b, x.ds, x.de); const nm = tf.find(y => y.f === 8);
      const d = [];
      for (const y of tf.filter(y => y.f === 1)) {
        if (y.w === 0) d.push(varint(b, y.ds)[0]);
        else { let p = y.ds; while (p < y.de) { let v; [v, p] = varint(b, p); d.push(v); } }
      }
      if (nm) dims.set(str(b, nm), d);
    }
    const shapeOf = n => n.op === 'MatMulNBits' ? [n.attrs.K, n.attrs.N]
      : (n.op === 'MatMul' && dims.has(n.ins[1]) ? dims.get(n.ins[1]) : null);
    nInfo.forEach((n, i) => { const sh = shapeOf(n); if (sh && sh[0] === NE.inter && sh[1] === NE.hidden) downIdx.push(i); });
    softmaxIdx.forEach((si, l) => {
      const end = l + 1 < softmaxIdx.length ? softmaxIdx[l + 1] : nInfo.length;
      for (let i = si + 1; i < end; i++) { const sh = shapeOf(nInfo[i]); if (sh && sh[0] === NE.hidden && sh[1] === NE.hidden) { oIdx.push(i); break; } }
    });
    if (downIdx.length !== nLayers || oIdx.length !== nLayers)
      throw new Error(`neuron gates: found ${downIdx.length} down_proj and ${oIdx.length} o_proj products for ${nLayers} layers`);
  }

  const inits = [], newNodes = new Map(), after = new Map();
  inits.push(tensorInt64(P + 'last', [], [-1]));
  if (opset >= 18) inits.push(tensorInt64(P + 'axes01', [2], [0, 1]));
  inits.push(tensorFloat(P + 'invL', [], [1 / nLayers]));
  softmaxIdx.forEach((ni, l) => {
    inits.push(tensorInt64(P + 'l' + l, [], [l]));
    const nf = fields(b, nodes[ni].ds, nodes[ni].de);
    const ins = nf.filter(y => y.f === 1), outs = nf.filter(y => y.f === 2);
    const scores = str(b, ins[0]), probs = str(b, outs[0]);
    const sl = `${P}s${l}`, biased = `${P}biased${l}`;
    const pre = [node('Gather', ['surface', P + 'l' + l], [sl], `${P}gather${l}`, [attrInt('axis', 0)]),
                 node('Add', [scores, sl], [biased], `${P}add${l}`)];
    // the Softmax node itself, with its first input renamed
    let first = true;
    const sm = cat(nf.map(y => {
      if (y.f === 1 && first) { first = false; return fStr(1, biased); }
      return b.subarray(y.s, y.e);
    }));
    const last = `${P}last${l}`, r = `${P}r${l}`, acc = l === 0 ? r : `${P}acc${l}`;
    const red = opset >= 18
      ? node('ReduceMean', [last, P + 'axes01'], [r], `${P}mean${l}`, [attrInt('keepdims', 0)])
      : node('ReduceMean', [last], [r], `${P}mean${l}`, [attrInts('axes', [0, 1]), attrInt('keepdims', 0)]);
    const post = [node('Gather', [probs, P + 'last'], [last], `${P}row${l}`, [attrInt('axis', 2)]), red];
    if (l > 0) post.push(node('Add', [l === 1 ? `${P}r0` : `${P}acc${l - 1}`, r], [acc], `${P}sum${l}`));
    if (l === nLayers - 1) post.push(node('Mul', [acc, P + 'invL'], ['received'], `${P}final`));
    newNodes.set(ni, [...pre, sm, ...post]);
  });
  if (NE) {
    const B = NE.band.length;
    inits.push(tensorInt64(P + 'pos1', [], [-1]));
    const rename = (ni, newFirst) => {   // the node with its first input renamed
      let first = true;
      return cat(nInfo[ni].nf.map(y => { if (y.f === 1 && first) { first = false; return fStr(1, newFirst); } return b.subarray(y.s, y.e); }));
    };
    const ffnRows = [], headRows = [];
    NE.band.forEach((l, bi) => {
      inits.push(tensorInt64(P + 'b' + bi, [], [bi]));
      for (const [kind, idx, gainIn, rows] of [['ffn', downIdx[l], 'ffn_gain', ffnRows], ['head', oIdx[l], 'head_gain', headRows]]) {
        const x = nInfo[idx].ins[0];
        const g = `${P}${kind}g${bi}`, y = `${P}${kind}x${bi}`, row = `${P}${kind}row${bi}`;
        const pre = [node('Gather', [gainIn, P + 'b' + bi], [g], `${P}${kind}gather${bi}`, [attrInt('axis', 0)]),
                     node('Gather', [x, P + 'pos1'], [kind === 'ffn' ? row + 'raw' : row], `${P}${kind}last${bi}`, [attrInt('axis', 1)])];
        if (kind === 'ffn') pre.push(node('Abs', [row + 'raw'], [row], `${P}ffnabs${bi}`));
        pre.push(node('Mul', [x, g], [y], `${P}${kind}mul${bi}`));
        rows.push(row);
        const prev = newNodes.get(idx) || [];
        newNodes.set(idx, [...pre, rename(idx, y), ...prev.slice(1)]);
      }
    });
    // the outputs are stacked right after the last band layer's products
    const lastL = NE.band[B - 1];
    newNodes.get(downIdx[lastL]).push(node('Concat', ffnRows, ['ffn_act'], `${P}ffncat`, [attrInt('axis', 0)]));
    newNodes.get(oIdx[lastL]).push(node('Concat', headRows, ['head_out'], `${P}headcat`, [attrInt('axis', 0)]));
  }
  // rebuild the graph: every field copied, the Softmax nodes expanded in place, then the extras
  const parts = [];
  let ni = -1;
  for (const x of gf) {
    if (x.f === 1) {
      ni++;
      if (newNodes.has(ni)) { for (const n of newNodes.get(ni)) parts.push(fLen(1, n)); continue; }
    }
    parts.push(b.subarray(x.s, x.e));
  }
  for (const t of inits) parts.push(fLen(5, t));
  parts.push(fLen(11, valueInfo('surface', 1, [nLayers, 'surface_len'])));
  parts.push(fLen(12, valueInfo('received', 1, ['surface_len'])));
  if (NE) {
    const B = NE.band.length;
    parts.push(fLen(11, valueInfo('ffn_gain', 1, [B, NE.inter])));
    parts.push(fLen(11, valueInfo('head_gain', 1, [B, NE.hidden])));
    parts.push(fLen(12, valueInfo('ffn_act', 1, [B, NE.inter])));
    parts.push(fLen(12, valueInfo('head_out', 1, [B, NE.hidden])));
  }
  // assemble the model in one allocation (the graph holds the weights: copy them only once)
  let glen = 0; for (const p of parts) glen += p.length;
  const out = [];
  for (const x of top) {
    if (x.f === 7) { out.push(cat([key(7, 2), encVarint(glen)])); out.push(...parts); }
    else out.push(b.subarray(x.s, x.e));
  }
  return { bytes: cat(out), opset, layers: softmaxIdx.length, neurons: !!NE };
}
