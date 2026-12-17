"use client";

import { useEffect, useState } from "react";

const SIDE_TOKENS = [
  // Left gutter
  { text: "1/√N", className: "left-[2%] top-[18%] text-sm animate-float-slow" },
  { text: "∑ xₙ", className: "left-[3%] top-[42%] text-lg animate-float-slower" },
  { text: "RRF(k)", className: "left-[1.5%] top-[68%] text-xs animate-float-slow" },
  { text: "§ 2.4", className: "left-[3.5%] top-[84%] text-xs animate-float-slower" },
  // Right gutter
  { text: "Δf = fs/N", className: "right-[2%] top-[22%] text-xs animate-float-slower" },
  { text: "PSD(ω)", className: "right-[3%] top-[48%] text-sm animate-float-slow" },
  { text: "∫ |X|²", className: "right-[2%] top-[72%] text-base animate-float-slower" },
  { text: "BM25", className: "right-[3.5%] top-[86%] text-xs animate-float-slow" },
];

export default function AmbientBackdrop() {
  const [pos, setPos] = useState({ x: 50, y: 20 });

  useEffect(() => {
    function handleMove(e: MouseEvent) {
      setPos({
        x: (e.clientX / window.innerWidth) * 100,
        y: (e.clientY / window.innerHeight) * 100,
      });
    }
    window.addEventListener("mousemove", handleMove, { passive: true });
    return () => window.removeEventListener("mousemove", handleMove);
  }, []);

  return (
    <div className="pointer-events-none fixed inset-0 overflow-hidden" aria-hidden="true">
      {/* Cursor-reactive slate/sky glow */}
      <div
        className="absolute inset-0 transition-[background] duration-300 ease-out"
        style={{
          background: `radial-gradient(520px circle at ${pos.x}% ${pos.y}%, rgba(56, 189, 248, 0.08), transparent 65%)`,
        }}
      />

      {/* Subtle floating math & retrieval tokens in side gutters */}
      <div className="hidden lg:block">
        {SIDE_TOKENS.map((item) => (
          <span
            key={item.text}
            className={`absolute select-none font-mono tracking-wide text-sky-200/25 drop-shadow-[0_0_8px_rgba(56,189,248,0.2)] ${item.className}`}
          >
            {item.text}
          </span>
        ))}
      </div>
    </div>
  );
}