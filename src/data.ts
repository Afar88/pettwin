import type { Rescue, TwinMatch } from './types';
import { cosineSimilarity } from './ml/embed';

let rescues: Rescue[] | null = null;

export async function loadRescues(): Promise<Rescue[]> {
  if (rescues) return rescues;
  const res = await fetch('/data/rescues.json');
  rescues = await res.json();
  return rescues!;
}

export function findTwins(query: Float32Array, all: Rescue[], topK = 3): TwinMatch[] {
  return all
    .map((rescue) => ({ rescue, similarity: cosineSimilarity(query, rescue.embedding) }))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, topK);
}
