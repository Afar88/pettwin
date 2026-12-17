import { useEffect, useRef } from 'react';
import type { Rescue } from './types';

// Side-by-side twin card — the shareable viral artifact.
// Rendered to canvas so users can download/share it as an image.
export function TwinCard({
  userPhotoUrl,
  rescue,
  similarity,
}: {
  userPhotoUrl: string;
  rescue: Rescue;
  similarity: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext('2d')!;
    const W = 800, H = 480;
    canvas.width = W;
    canvas.height = H;

    const draw = async () => {
      // warm gradient background
      const grad = ctx.createLinearGradient(0, 0, W, H);
      grad.addColorStop(0, '#fff7ed');
      grad.addColorStop(1, '#ffedd5');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      const loadImg = (src: string) =>
        new Promise<HTMLImageElement>((resolve, reject) => {
          const im = new Image();
          im.crossOrigin = 'anonymous';
          im.onload = () => resolve(im);
          im.onerror = reject;
          im.src = src;
        });

      const drawSquare = (img: HTMLImageElement, x: number, y: number, size: number) => {
        const s = Math.min(img.width, img.height);
        ctx.save();
        ctx.beginPath();
        ctx.roundRect(x, y, size, size, 24);
        ctx.clip();
        ctx.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, x, y, size, size);
        ctx.restore();
      };

      try {
        const [uimg, rimg] = await Promise.all([loadImg(userPhotoUrl), loadImg(rescue.photoUrl)]);
        drawSquare(uimg, 40, 90, 300);
        drawSquare(rimg, 460, 90, 300);
      } catch {
        // photos may be placeholder URLs in demo data — still render text
      }

      ctx.fillStyle = '#7c2d12';
      ctx.font = 'bold 44px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`${Math.round(similarity * 100)}% twins!`, W / 2, 60);

      ctx.font = '28px system-ui, sans-serif';
      ctx.fillStyle = '#9a3412';
      ctx.fillText('your pet', 190, 425);
      ctx.fillText(`${rescue.name} · waiting ${rescue.daysWaiting} days`, 610, 425);

      ctx.font = 'bold 24px system-ui, sans-serif';
      ctx.fillStyle = '#c2410c';
      ctx.fillText('PetTwin — sponsor a shelter twin 🐾', W / 2, 465);
    };

    draw();
  }, [userPhotoUrl, rescue, similarity]);

  const download = () => {
    const a = document.createElement('a');
    a.download = `pettwin-${rescue.name}.png`;
    a.href = canvasRef.current!.toDataURL('image/png');
    a.click();
  };

  return (
    <div className="twincard">
      <canvas ref={canvasRef} style={{ width: '100%', borderRadius: 16 }} />
      <button className="share" onClick={download}>⬇ Download twin card to share</button>
    </div>
  );
}
