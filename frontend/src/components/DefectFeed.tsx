import { FramePayload } from "../api/client";

export default function DefectFeed({ frames }: { frames: FramePayload[] }) {
  const cards = [];
  // most-recent first, only frames that contained defects, capped at 12
  for (let i = frames.length - 1; i >= 0 && cards.length < 12; i--) {
    const f = frames[i];
    if (f.defects.length === 0) continue;
    cards.push(f);
  }

  return (
    <div className="card">
      <div className="font-semibold mb-2">
        Defect Feed{" "}
        <span className="text-xs text-slate-400 ml-1">
          (multi-task net + ground truth)
        </span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2 max-h-[26rem] overflow-y-auto">
        {cards.map((f) => (
          <div
            key={f.pulse}
            className="rounded border border-slate-800 bg-slate-950 p-2 flex flex-col"
          >
            <div className="flex justify-between text-[10px] text-slate-400 mb-1">
              <span>{f.abs_meter.toFixed(3)}m</span>
              <span>p{f.pulse}</span>
            </div>
            {f.image_jpeg_b64 ? (
              <img
                src={`data:image/jpeg;base64,${f.image_jpeg_b64}`}
                className="w-full rounded"
                alt=""
              />
            ) : (
              <div className="text-xs text-slate-600 italic">no img</div>
            )}
            <div className="flex flex-wrap gap-1 mt-1">
              {f.defects.slice(0, 4).map((d, idx) => (
                <span
                  key={idx}
                  className={`text-[10px] px-1.5 py-0.5 rounded ${
                    d.source === "gt"
                      ? "bg-slate-800 text-slate-300"
                      : "bg-amber-900/60 text-amber-200"
                  }`}
                >
                  {d.cls}
                  {d.long_um ? ` ${d.long_um.toFixed(0)}μm` : ""}
                </span>
              ))}
              {f.defects.length > 4 && (
                <span className="text-[10px] text-slate-500">
                  +{f.defects.length - 4}
                </span>
              )}
            </div>
          </div>
        ))}
        {cards.length === 0 && (
          <div className="text-xs text-slate-500 col-span-full">
            no defects in window yet
          </div>
        )}
      </div>
    </div>
  );
}
