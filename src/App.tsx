import { useCallback, useEffect, useRef, useState } from 'react';
import { loadModel, embedImage } from './ml/embed';
import { loadRescues, findTwins } from './data';
import { TIERS } from './types';
import type { Rescue, TwinMatch, SponsorTier } from './types';
import { TwinCard } from './TwinCard';

type Step = 'landing' | 'upload' | 'matching' | 'result';

export default function App() {
  const [step, setStep] = useState<Step>('landing');
  const [matches, setMatches] = useState<TwinMatch[]>([]);
  const [userPhotoUrl, setUserPhotoUrl] = useState<string>('');
  const [error, setError] = useState<string>('');
  const [sponsored, setSponsored] = useState<SponsorTier | null>(null);
  const [matchPct, setMatchPct] = useState(0);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    // warm the model + index in the background while the user reads the landing page
    loadModel().catch(() => setError('model failed to load'));
    loadRescues().catch(() => setError('rescue index failed to load'));
  }, []);

  const onFile = useCallback(async (file: File) => {
    setError('');
    setStep('matching');
    setMatchPct(0);
    const url = URL.createObjectURL(file);
    setUserPhotoUrl(url);
    try {
      const img = await createImageBitmap(file);
      // fake-progress for UX while inference runs
      const tick = setInterval(() => setMatchPct((p) => Math.min(p + 7, 92)), 120);
      const emb = await embedImage(img);
      const all = await loadRescues();
      clearInterval(tick);
      setMatchPct(100);
      const twins = findTwins(emb, all, 3);
      setMatches(twins);
      setTimeout(() => setStep('result'), 450);
    } catch (e) {
      setError('Could not read that photo — try a clear shot of your pet’s face.');
      setStep('upload');
    }
  }, []);

  const top: Rescue | null = matches[0]?.rescue ?? null;

  return (
    <div className="app">
      <header className="brand">
        <span className="logo">🐾</span> PetTwin
      </header>

      {step === 'landing' && (
        <section className="hero">
          <h1>Your pet has a twin<br />waiting in a shelter.</h1>
          <p className="sub">
            Upload a photo of your pet. Our vision model finds the rescue animal
            who looks most like them — and you can sponsor their care until they
            find a home.
          </p>
          <button className="cta" onClick={() => { setStep('upload'); fileRef.current?.click(); }}>
            Find my pet’s twin
          </button>
          <p className="fine">100% of sponsorships go to shelters · runs entirely in your browser</p>
        </section>
      )}

      <input
        ref={fileRef}
        type="file"
        accept="image/*"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onFile(f);
        }}
      />

      {step === 'upload' && (
        <section className="upload" onClick={() => fileRef.current?.click()}>
          <div className="dropzone">
            <p>📷 Tap to upload a photo of your pet</p>
            {error && <p className="error">{error}</p>}
          </div>
        </section>
      )}

      {step === 'matching' && (
        <section className="matching">
          <h2>Searching thousands of rescue animals…</h2>
          <div className="progress"><div className="bar" style={{ width: `${matchPct}%` }} /></div>
        </section>
      )}

      {step === 'result' && top && (
        <section className="result">
          <h2>
            Meet {top.name} — {Math.round(matches[0].similarity * 100)}% twin
          </h2>
          <p className="waitline">
            {top.daysWaiting > 0
              ? `Waiting ${top.daysWaiting} days for a home at ${top.shelter}`
              : `At ${top.shelter}`}
          </p>

          <TwinCard userPhotoUrl={userPhotoUrl} rescue={top} similarity={matches[0].similarity} />

          {top.story && <p className="story">{top.story}</p>}

          <h3>Sponsor {top.name}</h3>
          <div className="tiers">
            {(Object.keys(TIERS) as SponsorTier[]).map((t) => (
              <button
                key={t}
                className={`tier ${sponsored === t ? 'chosen' : ''}`}
                onClick={() => setSponsored(t)}
              >
                <b>{TIERS[t].label}</b>
                <span className="price">${TIERS[t].price}{t === 'angel' ? '/mo' : ''}</span>
                <span className="blurb">{TIERS[t].blurb}</span>
              </button>
            ))}
          </div>

          {sponsored && (
            <div className="sponsor-sim">
              <p>
                💛 Thank you! In the live system this opens the shelter’s payment link
                (simulated in this demo). {top.name}’s shelter receives <b>${TIERS[sponsored].price}</b>.
              </p>
            </div>
          )}

          {matches.length > 1 && (
            <>
              <h3>More lookalikes waiting</h3>
              <div className="others">
                {matches.slice(1).map((m) => (
                  <div key={m.rescue.id} className="other">
                    <img src={m.rescue.photoUrl} alt={m.rescue.name} />
                    <p><b>{m.rescue.name}</b> · {Math.round(m.similarity * 100)}%</p>
                    <p className="small">{m.rescue.daysWaiting} days waiting</p>
                  </div>
                ))}
              </div>
            </>
          )}
        </section>
      )}

      <footer className="foot">
        <p>PetTwin — turning “they look just like mine” into shelter funding.</p>
      </footer>
    </div>
  );
}
