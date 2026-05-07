import { FramePayload } from "../api/client";

export default function OcrPanel({ frames }: { frames: FramePayload[] }) {
  // most recent N print readings
  const recent = [];
  for (let i = frames.length - 1; i >= 0 && recent.length < 6; i--) {
    if (frames[i].ocr_text) recent.push(frames[i]);
  }
  const current = recent[0];

  return (
    <div className="card">
      <div className="font-semibold mb-2">
        Print / Meter Mark OCR{" "}
        <span className="text-xs text-slate-400 ml-1">
          (CRAFT + CRNN + layout rules)
        </span>
      </div>
      {current ? (
        <div className="text-3xl font-mono mb-2">
          {current.ocr_text}{" "}
          {current.layout_anomaly && (
            <span className="text-base px-2 py-1 rounded bg-bad text-slate-900 align-middle ml-2">
              {current.layout_note || "anomaly"}
            </span>
          )}
        </div>
      ) : (
        <div className="text-slate-500 italic mb-2">awaiting first reading…</div>
      )}
      <div className="grid grid-cols-2 gap-2 text-xs">
        {recent.map((f) => (
          <div
            key={f.pulse}
            className={`rounded border p-2 ${
              f.layout_anomaly
                ? "border-bad/60 bg-bad/10"
                : "border-slate-800 bg-slate-950"
            }`}
          >
            <div className="flex justify-between text-slate-400">
              <span>{f.abs_meter.toFixed(3)}m</span>
              <span>conf {f.ocr_conf.toFixed(2)}</span>
            </div>
            <div className="font-mono mt-0.5">{f.ocr_text}</div>
            {f.layout_anomaly && (
              <div className="text-[10px] text-bad mt-0.5">
                ⚠ {f.layout_note}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
