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
  return l2normalize(out);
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

export function cosineSimilarity(a: Float32Array, b: number[]): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot; // both normalized → dot == cosine
}
