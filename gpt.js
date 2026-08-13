/**
 * Minimal GPT training and inference in pure JS. No dependencies.
 * Javascript port of @karpathy's Python implementation.
 *
 * OVERVIEW:
 * This script implements a mini GPT (Generative Pre-trained Transformer) from scratch.
 * It trains a character-level language model on text from input.txt: given a sequence
 * of characters, it learns to predict the next character. Uses no ML libraries -
 * implements its own autograd (automatic differentiation) and transformer blocks.
 *
 * ARCHITECTURE:
 * - Character-level tokenizer (vocab = unique chars in data + <BOS>)
 * - Embedding layer (token + position embeddings)
 * - Transformer blocks: multi-head self-attention + MLP (Squared ReLU)
 * - RMSNorm instead of LayerNorm
 * - Causal masking via keys/values accumulated from past positions only
 */

import fs from 'fs';

// -----------------------------------------------------------------------------
// RANDOM NUMBER UTILITIES
// Reproducible random numbers for weight init and sampling.
// Linear Congruential Generator (LCG): same seed -> same sequence.
// -----------------------------------------------------------------------------

function createRandom(seed) {
  return function () {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
}
const random = createRandom(42);

/** Box-Muller transform: convert uniform [0,1] to Gaussian N(mean, std^2). */
function gauss(mean, std) {
  const u1 = random();
  const u2 = random();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * std;
}

/** Fisher-Yates shuffle in-place. Uses our seeded PRNG for reproducibility. */
function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

/** Sample index i with probability proportional to weights[i]. Used for temperature sampling. */
function weightedChoice(weights) {
  const sum = weights.reduce((a, b) => a + b, 0);
  let r = random() * sum;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return weights.length - 1;
}

// -----------------------------------------------------------------------------
// DATA LOADING & SPLIT
// Reads input.txt; each line is one document (e.g. one name). 90% train, 10% val.
// -----------------------------------------------------------------------------
const content = fs.readFileSync('input.txt', 'utf8').trim();
const allDocs = content.split('\n').filter((l) => l.trim());
shuffle(allDocs);
const split = Math.floor(allDocs.length * 0.9);
const docs = allDocs.slice(0, split);
const valDocs = allDocs.slice(split);
console.log(`num docs: ${docs.length} train, ${valDocs.length} val`);

// -----------------------------------------------------------------------------
// TOKENIZER (character-level)
// Vocab = {<BOS>, a, b, ..., z, ...} - all unique chars in training data.
// <BOS> = begin-of-sequence token, used to start generation and wrap documents.
// -----------------------------------------------------------------------------
const chars = ['<BOS>', ...[...new Set([...docs.join('')])].sort()];
const vocabSize = chars.length;
const stoi = Object.fromEntries(chars.map((ch, i) => [ch, i]));
const itos = Object.fromEntries(chars.map((ch, i) => [i, ch]));
const BOS = stoi['<BOS>'];
console.log(`vocab size: ${vocabSize}`);

/** Wrap a document into BOS-delimited token ids. */
export const tokenize = (doc) => [BOS, ...[...doc].map((ch) => stoi[ch]), BOS];

// -----------------------------------------------------------------------------
// AUTOGRAD: Value class for automatic differentiation
// Each Value holds a scalar, its gradient, and a _backward function. Operations
// (add, mul, etc.) build a DAG; backward() traverses it in reverse topological
// order to accumulate gradients via the chain rule.
// -----------------------------------------------------------------------------
class Value {
  constructor(data, children = [], op = '') {
    this.data = data;       // scalar value
    this.grad = 0;         // gradient w.r.t. loss (accumulated during backward)
    this._backward = () => {}; // chain-rule contribution for this node
    this._prev = children; // inputs to this computation
    this._op = op;         // operation name (for debugging)
  }

  add(other) {
    other = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data + other.data, [this, other], '+');
    out._backward = () => {
      this.grad += out.grad;
      other.grad += out.grad;
    };
    return out;
  }

  mul(other) {
    other = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data * other.data, [this, other], '*');
    out._backward = () => {
      this.grad += other.data * out.grad;
      other.grad += this.data * out.grad;
    };
    return out;
  }

  pow(other) {
    const out = new Value(this.data ** other, [this], `**${other}`);
    out._backward = () => {
      this.grad += other * this.data ** (other - 1) * out.grad;
    };
    return out;
  }

  log() {
    const out = new Value(Math.log(this.data), [this], 'log');
    out._backward = () => {
      this.grad += (1 / this.data) * out.grad;
    };
    return out;
  }

  exp() {
    const out = new Value(Math.exp(this.data), [this], 'exp');
    out._backward = () => {
      this.grad += out.data * out.grad;
    };
    return out;
  }

  relu() {
    const out = new Value(this.data < 0 ? 0 : this.data, [this], 'ReLU');
    out._backward = () => {
      this.grad += (out.data > 0 ? 1 : 0) * out.grad;
    };
    return out;
  }

  neg() {
    return this.mul(-1);
  }
  sub(other) {
    return this.add((other instanceof Value ? other : new Value(other)).neg());
  }
  div(other) {
    const o = other instanceof Value ? other : new Value(other);
    return this.mul(o.pow(-1));
  }

  /** Run backward pass: topological sort, then apply _backward in reverse order. */
  backward() {
    const topo = [];
    const visited = new Set();
    const buildTopo = (v) => {
      if (!visited.has(v)) {
        visited.add(v);
        v._prev.forEach((c) => buildTopo(c));
        topo.push(v);
      }
    };
    buildTopo(this);
    this.grad = 1;
    topo.reverse().forEach((v) => v._backward());
  }
}

// -----------------------------------------------------------------------------
// MODEL HYPERPARAMETERS
// nEmbd: embedding dimension. nHead: attention heads. nLayer: transformer blocks.
// blockSize: max context length (chars). headDim = nEmbd/nHead.
// -----------------------------------------------------------------------------
const nEmbd = 16;
const nHead = 4;
const nLayer = 1;
const blockSize = 8;
const headDim = nEmbd / nHead;

/** Fresh (empty) per-layer KV caches for one forward pass. */
export const emptyCache = () => Array.from({ length: nLayer }, () => []);

/** Create nout x nin matrix of Value objects, initialized with Gaussian(0, std). */
function matrix(nout, nin, std = 0.02) {
  const m = [];
  for (let i = 0; i < nout; i++) {
    const row = [];
    for (let j = 0; j < nin; j++) row.push(new Value(gauss(0, std)));
    m.push(row);
  }
  return m;
}

// -----------------------------------------------------------------------------
// PARAMETER STORAGE (stateDict)
// wte: token embeddings [vocab x nEmbd]. wpe: position embeddings [blockSize x nEmbd].
// lm_head: output projection to vocab logits [vocab x nEmbd].
// Per layer: attn_wq, attn_wk, attn_wv (Q,K,V), attn_wo (output proj),
// mlp_fc1, mlp_fc2 (expansion 4x, then project back). std=0 for output projections.
// -----------------------------------------------------------------------------
const stateDict = {
  wte: matrix(vocabSize, nEmbd),
  wpe: matrix(blockSize, nEmbd),
  lm_head: matrix(vocabSize, nEmbd),
};
for (let i = 0; i < nLayer; i++) {
  stateDict[`layer${i}.attn_wq`] = matrix(nEmbd, nEmbd);
  stateDict[`layer${i}.attn_wk`] = matrix(nEmbd, nEmbd);
  stateDict[`layer${i}.attn_wv`] = matrix(nEmbd, nEmbd);
  stateDict[`layer${i}.attn_wo`] = matrix(nEmbd, nEmbd, 0);
  stateDict[`layer${i}.mlp_fc1`] = matrix(4 * nEmbd, nEmbd);
  stateDict[`layer${i}.mlp_fc2`] = matrix(nEmbd, 4 * nEmbd, 0);
}

const params = [];
Object.values(stateDict).forEach((mat) => {
  mat.forEach((row) => row.forEach((p) => params.push(p)));
});
console.log(`num params: ${params.length}`);

// -----------------------------------------------------------------------------
// MODEL PRIMITIVES
// -----------------------------------------------------------------------------

/** Linear layer: out = x @ w^T. x is vector, w is [nout x nin] matrix. */
function linear(x, w) {
  return w.map((wo) => wo.reduce((s, wi, j) => s.add(wi.mul(x[j])), new Value(0)));
}

/** Softmax with numerical stability: subtract max before exp to avoid overflow. */
function softmax(logits) {
  const maxVal = Math.max(...logits.map((v) => v.data));
  const exps = logits.map((v) => v.sub(maxVal).exp());
  const total = exps.reduce((a, b) => a.add(b), new Value(0));
  return exps.map((e) => e.div(total));
}

/** RMSNorm: scale each element by 1/sqrt(mean(x^2) + eps). Pre-norm style. */
function rmsnorm(x) {
  const ms = x.reduce((s, xi) => s.add(xi.mul(xi)), new Value(0)).div(x.length);
  const scale = ms.add(1e-5).pow(-0.5);
  return x.map((xi) => xi.mul(scale));
}

/**
 * Single forward step: process one token at position posId.
 * Keys/values are CACHE arrays: append current (k,v) for causal attention.
 * Each layer only attends to past positions via keys[li][0..posId], values[li][0..posId].
 * Returns logits over vocab for next-token prediction.
 */
function gpt(tokenId, posId, keys, values) {
  // Token + position embedding, then input norm
  let x = stateDict.wte[tokenId].map((t, i) => t.add(stateDict.wpe[posId][i]));
  x = rmsnorm(x);

  for (let li = 0; li < nLayer; li++) {
    const xResidual = [...x];
    x = rmsnorm(x);
    // Q, K, V projections; append K,V to cache for causal attention
    let q = linear(x, stateDict[`layer${li}.attn_wq`]);
    let k = linear(x, stateDict[`layer${li}.attn_wk`]);
    let v = linear(x, stateDict[`layer${li}.attn_wv`]);
    keys[li].push(k);
    values[li].push(v);

    // Multi-head attention: each head attends over past positions only
    const xAttn = [];
    for (let h = 0; h < nHead; h++) {
      const hs = h * headDim;
      const qH = q.slice(hs, hs + headDim);
      const kH = keys[li].map((ki) => ki.slice(hs, hs + headDim));
      const vH = values[li].map((vi) => vi.slice(hs, hs + headDim));
      // attention scores: q @ k^T / sqrt(d_k), scaled dot-product
      const attnLogits = kH.map((_, t) =>
        qH.reduce((s, qj, j) => s.add(qj.mul(kH[t][j])), new Value(0)).div(headDim ** 0.5)
      );
      const attnWeights = softmax(attnLogits);
      const headOut = [];
      for (let j = 0; j < headDim; j++) {
        headOut.push(
          attnWeights.reduce((s, aw, t) => s.add(aw.mul(vH[t][j])), new Value(0))
        );
      }
      xAttn.push(...headOut);
    }
    // Attention output + residual
    x = linear(xAttn, stateDict[`layer${li}.attn_wo`]).map((a, i) => a.add(xResidual[i]));

    // MLP: fc1 -> ReLU^2 (Squared ReLU) -> fc2 + residual
    const xRes2 = [...x];
    x = rmsnorm(x);
    x = linear(x, stateDict[`layer${li}.mlp_fc1`]).map((xi) => xi.relu().pow(2));
    x = linear(x, stateDict[`layer${li}.mlp_fc2`]).map((a, i) => a.add(xRes2[i]));
  }

  return linear(x, stateDict.lm_head);
}

// -----------------------------------------------------------------------------
// ADAM OPTIMIZER
// m,v = first/second moment estimates. Bias correction for early steps.
// Learning rate decays linearly over steps (1 -> 0).
// -----------------------------------------------------------------------------
const lr = 1e-2;
const beta1 = 0.9;
const beta2 = 0.95;
const eps = 1e-8;
const m = params.map(() => 0);
const v = params.map(() => 0);

// -----------------------------------------------------------------------------
// TRAINING LOOP
// For each step: pick a doc, tokenize with BOS wrapper, run forward for positions
// 0..n-1 predicting next token. Loss = mean cross-entropy over positions.
// Backward, then Adam update. Keys/values reset per document.
// -----------------------------------------------------------------------------
const numSteps = 500;
for (let step = 0; step < numSteps; step++) {
  const doc = docs[step % docs.length];
  const tokens = tokenize(doc);
  const n = Math.min(blockSize, tokens.length - 1);

  const keys = emptyCache();
  const values = emptyCache();

  const losses = [];
  for (let posId = 0; posId < n; posId++) {
    // Cross-entropy: -log P(correct_next_token)
    const tokenId = tokens[posId];
    const targetId = tokens[posId + 1];
    const logits = gpt(tokenId, posId, keys, values);
    const probs = softmax(logits);
    losses.push(probs[targetId].log().neg());
  }
  const loss = losses.reduce((a, b) => a.add(b), new Value(0)).div(n);

  loss.backward();

  // Adam step with decayed lr
  const lrT = lr * (1 - step / numSteps);
  params.forEach((p, i) => {
    m[i] = beta1 * m[i] + (1 - beta1) * p.grad;
    v[i] = beta2 * v[i] + (1 - beta2) * p.grad * p.grad;
    const mHat = m[i] / (1 - Math.pow(beta1, step + 1));
    const vHat = v[i] / (1 - Math.pow(beta2, step + 1));
    p.data -= lrT * mHat / (Math.sqrt(vHat) + eps);
    p.grad = 0;
  });

  console.log(`step ${String(step + 1).padStart(4)} / ${numSteps} | loss ${loss.data.toFixed(4)}`);
}

// -----------------------------------------------------------------------------
// EVALUATION
// Compute validation loss, perplexity (exp(loss)), and next-char accuracy.
// No gradients needed; uses .data for numeric ops.
// -----------------------------------------------------------------------------
let valLossSum = 0;
let valCorrect = 0;
let valTotal = 0;
for (const doc of valDocs.slice(0, 500)) {
  const tokens = tokenize(doc);
  const n = Math.min(blockSize, tokens.length - 1);
  const keys = emptyCache();
  const values = emptyCache();
  for (let posId = 0; posId < n; posId++) {
    const logits = gpt(tokens[posId], posId, keys, values);
    const probs = softmax(logits);
    valLossSum += probs[tokens[posId + 1]].log().neg().data;
    const pred = logits.reduce((best, v, i) => (v.data > logits[best].data ? i : best), 0);
    if (pred === tokens[posId + 1]) valCorrect++;
    valTotal++;
  }
}
const valLoss = valLossSum / valTotal;
const perplexity = Math.exp(valLoss);
const accuracy = (valCorrect / valTotal * 100).toFixed(1);
console.log(`\n--- eval ---\nval loss: ${valLoss.toFixed(4)} | perplexity: ${perplexity.toFixed(2)} | accuracy: ${accuracy}%`);
console.log('(val loss: cross-entropy on held-out names, lower better. perplexity: exp(loss), effective choices per token. accuracy: % of correct next-char predictions; random baseline ~3.7%)');

// -----------------------------------------------------------------------------
// INFERENCE (sampling)
// Start with BOS, autoregressively sample next token from softmax(logits/temp).
// Temperature < 1 sharpens distribution (more deterministic); > 1 flattens.
// Stop on BOS or when blockSize reached.
// -----------------------------------------------------------------------------
const temperature = 0.6;
console.log('\n--- inference ---');
for (let sampleIdx = 0; sampleIdx < 20; sampleIdx++) {
  const keys = emptyCache();
  const values = emptyCache();
  let tokenId = BOS;
  process.stdout.write(`sample ${sampleIdx + 1}: `);
  for (let posId = 0; posId < blockSize; posId++) {
    const logits = gpt(tokenId, posId, keys, values);
    const probs = softmax(logits.map((l) => new Value(l.data / temperature)));
    tokenId = weightedChoice(probs.map((p) => p.data));
    if (tokenId === BOS) break;
    process.stdout.write(itos[tokenId]);
  }
  console.log();
}
