export interface Rescue {
  id: string;
  name: string;
  species: 'dog' | 'cat' | 'other';
  breed: string;
  age: string;
  shelter: string;
  state: string;
  photoUrl: string;
  daysWaiting: number;
  embedding: number[];
  story?: string;
}

export interface TwinMatch {
  rescue: Rescue;
  similarity: number; // cosine similarity 0..1
}

export type SponsorTier = 'bowl' | 'care' | 'vet' | 'angel';

export const TIERS: Record<SponsorTier, { label: string; price: number; blurb: string }> = {
  bowl:  { label: 'Fill a Bowl',   price: 5,  blurb: "A week of meals for your pet's twin" },
  care:  { label: 'Care Package',  price: 15, blurb: 'Food, treats and a comfy blanket' },
  vet:   { label: 'Vet Check',     price: 40, blurb: 'Covers a basic health check-up' },
  angel: { label: 'Twin Angel',    price: 12, blurb: 'Monthly — ongoing care until adoption' },
};
