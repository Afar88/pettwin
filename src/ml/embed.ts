// Client-side pet image embedding via ONNX Runtime Web.
// The model runs entirely in the browser — $0 server inference cost,
// which is central to PetTwin's budget-deployment story.
import * as ort from 'onnxruntime-web';

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;

let session: ort.InferenceSession | null = null;

export async function loadModel(url = '/model/pet-embedder.onnx'): Promise<void> {
  if (session) return;
  session = await ort.InferenceSession.create(url, {
    executionProviders: ['webgl', 'wasm'],
  });
}

export async function embedImage(image: HTMLImageElement | ImageBitmap): Promise<Float32Array> {
  if (!session) throw new Error('model not loaded — call loadModel() first');
  const tensor = await preprocess(image);
  const inputName = session.inputNames[0];
  const output = await session.run({ [inputName]: tensor });
  const out = output[session.outputNames[0]].data as Float32Array;
  // server-side PCA was fit on L2-normalized embeddings — match that here
  const projected = await projectPca(l2normalize(out));
  return l2normalize(projected);
}

// PCA projection matching the server-side compressed index:
// z[c] = sum_d components[c][d] * (x[d] - mean[d])
let pcaMean: Float32Array | null = null;
let pcaComp: Float32Array | null = null;
const PCA_IN = 1280;
const PCA_OUT = 64;

async function loadPca(): Promise<void> {
  if (pcaMean && pcaComp) return;
  const buf = await (await fetch('/data/pca.bin')).arrayBuffer();
  const all = new Float32Array(buf);
  pcaMean = all.slice(0, PCA_IN);
  pcaComp = all.slice(PCA_IN, PCA_IN + PCA_OUT * PCA_IN);
}

async function projectPca(x: Float32Array): Promise<Float32Array> {
  await loadPca();
  const z = new Float32Array(PCA_OUT);
  for (let c = 0; c < PCA_OUT; c++) {
    const rowOff = c * PCA_IN;
    let acc = 0;
    for (let d = 0; d < PCA_IN; d++) {
      acc += pcaComp![rowOff + d] * (x[d] - pcaMean![d]);
    }
    z[c] = acc;
  }
  return z;
}

const SIZE = 224;

async function preprocess(img: HTMLImageElement | ImageBitmap): Promise<ort.Tensor> {
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d')!;
  // center-crop to square then resize
  const w = img.width, h = img.height;
  const s = Math.min(w, h);
  ctx.drawImage(img, (w - s) / 2, (h - s) / 2, s, s, 0, 0, SIZE, SIZE);
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  // ImageNet normalization, CHW float32
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  const chw = new Float32Array(3 * SIZE * SIZE);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < SIZE * SIZE; i++) {
      chw[c * SIZE * SIZE + i] = ((data[i * 4 + c] / 255) - mean[c]) / std[c];
    }
  }
  return new ort.Tensor('float32', chw, [1, 3, SIZE, SIZE]);
}

function l2normalize(v: Float32Array): Float32Array {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot; // both normalized → dot == cosine
}
