import { useState } from "react";
import { getTrace } from "../api/client";

export default function TraceQuery() {
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(2);
  const [data, setData] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function run() {
    setBusy(true);
    setErr(null);
    try {
      const r = await getTrace(start, end);
      setData(r);
    } catch (e: any) {
      setErr(e.message || "query failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card">
      <div className="font-semibold mb-2">Meter Traceback</div>
      <div className="flex items-end gap-2 mb-3">
        <label className="text-xs text-slate-400 flex flex-col">
          start (m)
          <input
            type="number"
            step={0.1}
            min={0}
            value={start}
            onChange={(e) => setStart(parseFloat(e.target.value))}
            className="bg-slate-950 border border-slate-800 rounded px-2 py-1 text-sm w-24"
          />
        </label>
        <label className="text-xs text-slate-400 flex flex-col">
          end (m)
          <input
            type="number"
            step={0.1}
            min={0}
            value={end}
            onChange={(e) => setEnd(parseFloat(e.target.value))}
            className="bg-slate-950 border border-slate-800 rounded px-2 py-1 text-sm w-24"
          />
        </label>
        <button
          onClick={run}
          disabled={busy}
          className="px-3 py-1 rounded bg-accent/80 hover:bg-accent text-slate-900 font-semibold text-sm disabled:opacity-50"
        >
          {busy ? "querying…" : "query"}
        </button>
        {err && <span className="text-xs text-bad">{err}</span>}
      </div>
      {data && (
        <div className="text-xs">
          <div className="text-slate-400 mb-1">
            {data.n} frames in [{data.start_m}m, {data.end_m}m]
          </div>
          <div className="max-h-72 overflow-y-auto">
            <table className="w-full">
              <thead className="text-slate-500 text-left">
                <tr>
                  <th className="py-1">m</th>
                  <th>pulse</th>
                  <th>d (μm)</th>
                  <th>defects</th>
                  <th>print</th>
                  <th>flags</th>
                </tr>
              </thead>
              <tbody className="font-mono">
                {data.frames.map((f: any) => (
                  <tr key={f.id} className="border-t border-slate-800/50">
                    <td className="py-0.5">{f.abs_meter.toFixed(4)}</td>
                    <td>{f.pulse}</td>
                    <td>{f.diameters[0]?.value_um.toFixed(0) ?? "—"}</td>
                    <td>{f.defects.length}</td>
                    <td>{f.prints[0]?.text ?? ""}</td>
                    <td className="text-bad">
                      {f.diameters[0]?.bamboo_alarm ? "🎋" : ""}
                      {f.prints[0]?.layout_anomaly ? "✏" : ""}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
