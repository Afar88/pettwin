import type { Rescue, TwinMatch } from './types';

export interface RescueIndex {
  rescues: Rescue[];
  // row-major float32 matrix, one L2-normalized 64-dim embedding per rescue
  embeddings: Float32Array;
  dims: number;
}

let index: RescueIndex | null = null;

export async function loadRescues(): Promise<RescueIndex> {
  if (index) return index;
  const [metaRes, embRes] = await Promise.all([
    fetch('/data/rescues.json'),
    fetch('/data/embeddings.bin'),
  ]);
  const rescues = (await metaRes.json()) as Rescue[];
  const buf = await embRes.arrayBuffer();
  const embeddings = new Float32Array(buf);
  const dims = 64;
  if (embeddings.length !== rescues.length * dims) {
    throw new Error(`embedding matrix size mismatch: ${embeddings.length} vs ${rescues.length * dims}`);
  }
  index = { rescues, embeddings, dims };
  return index;
}

// both query and matrix rows are L2-normalized → dot product is cosine similarity
export function findTwins(query: Float32Array, idx: RescueIndex, topK = 3): TwinMatch[] {
  const { rescues, embeddings, dims } = idx;
  const scores = new Float32Array(rescues.length);
  for (let r = 0; r < rescues.length; r++) {
    const off = r * dims;
    let dot = 0;
    for (let d = 0; d < dims; d++) dot += query[d] * embeddings[off + d];
    scores[r] = dot;
  }
  const order = Array.from({ length: rescues.length }, (_, i) => i);
  order.sort((a, b) => scores[b] - scores[a]);
  return order.slice(0, topK).map((i) => ({ rescue: rescues[i], similarity: scores[i] }));
}
