import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";

type Pt = { freq: number; mag: number; isPeak: boolean };

export default function FFTSpectrum({
  freqs,
  spectrum,
  peakFreq,
  bamboo,
  snrDb,
  periodM,
}: {
  freqs: number[];
  spectrum: number[];
  peakFreq: number;
  bamboo: boolean;
  snrDb: number;
  periodM: number;
}) {
  const data: Pt[] = freqs.map((f, i) => ({
    freq: f,
    mag: spectrum[i] || 0,
    isPeak: Math.abs(f - peakFreq) < 0.001,
  }));

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-2">
        <div className="font-semibold">
          FFT Spectrum{" "}
          <span className="text-xs text-slate-400 ml-1">
            (bamboo defect detection)
          </span>
        </div>
        <div className="flex gap-3 text-xs">
          <span>peak T: {periodM > 0 ? periodM.toFixed(2) + "m" : "—"}</span>
          <span>SNR: {snrDb.toFixed(1)} dB</span>
          <span
            className={`px-2 py-0.5 rounded ${
              bamboo ? "bg-bad text-slate-900" : "bg-slate-800 text-slate-400"
            }`}
          >
            {bamboo ? "BAMBOO ALARM" : "OK"}
          </span>
        </div>
      </div>
      <div style={{ width: "100%", height: 180 }}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 8 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
            <XAxis
              dataKey="freq"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              tickFormatter={(v) => v.toFixed(1)}
              label={{
                value: "spatial freq (cyc/m)",
                fill: "#64748b",
                fontSize: 10,
                position: "insideBottom",
                offset: -2,
              }}
            />
            <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
            <Tooltip
              contentStyle={{ background: "#0f172a", border: "1px solid #1e293b" }}
              formatter={(v: number) => [`${v.toFixed(2)} μm`, "amp"]}
              labelFormatter={(v: number) => `${v.toFixed(2)} cyc/m`}
            />
            <Bar dataKey="mag">
              {data.map((d, i) => (
                <Cell
                  key={i}
                  fill={d.isPeak && bamboo ? "#f87171" : d.isPeak ? "#fbbf24" : "#38bdf8"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
