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
export function patchModel(bytes, nLayers) {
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
  // assemble the model in one allocation (the graph holds the weights: copy them only once)
  let glen = 0; for (const p of parts) glen += p.length;
  const out = [];
  for (const x of top) {
    if (x.f === 7) { out.push(cat([key(7, 2), encVarint(glen)])); out.push(...parts); }
    else out.push(b.subarray(x.s, x.e));
  }
  return { bytes: cat(out), opset, layers: softmaxIdx.length };
}
