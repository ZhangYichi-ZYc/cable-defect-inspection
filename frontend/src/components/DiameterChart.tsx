import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  ReferenceArea,
} from "recharts";
import { useMemo } from "react";

type Pt = { meter: number; pred: number; gt: number; bamboo: boolean };

export default function DiameterChart({
  history,
  nominalUm,
  toleranceUm,
}: {
  history: Pt[];
  nominalUm: number;
  toleranceUm: number;
}) {
  const data = useMemo(
    () =>
      history.map((p) => ({
        meter: p.meter,
        pred: p.pred,
        gt: p.gt,
        bamboo: p.bamboo,
      })),
    [history]
  );
  const upper = nominalUm + toleranceUm;
  const lower = nominalUm - toleranceUm;
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-2">
        <div className="font-semibold">Diameter (sub-pixel, DSNT)</div>
        <div className="text-xs text-slate-400">
          target ±{toleranceUm} μm around {nominalUm / 1000} mm
        </div>
      </div>
      <div style={{ width: "100%", height: 220 }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 8 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
            <XAxis
              dataKey="meter"
              type="number"
              domain={["dataMin", "dataMax"]}
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              tickFormatter={(v) => `${v.toFixed(2)}m`}
            />
            <YAxis
              domain={[lower - 50, upper + 50]}
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              tickFormatter={(v) => `${(v / 1000).toFixed(2)}mm`}
            />
            <Tooltip
              contentStyle={{ background: "#0f172a", border: "1px solid #1e293b" }}
              labelFormatter={(v: number) => `${v.toFixed(3)} m`}
              formatter={(v: number, k) => [`${v.toFixed(1)} μm`, k]}
            />
            <ReferenceLine y={upper} stroke="#fbbf24" strokeDasharray="3 3" />
            <ReferenceLine y={lower} stroke="#fbbf24" strokeDasharray="3 3" />
            <ReferenceLine y={nominalUm} stroke="#475569" strokeDasharray="2 2" />
            <Line
              type="monotone"
              dataKey="pred"
              stroke="#4ade80"
              dot={false}
              strokeWidth={1.5}
              isAnimationActive={false}
              name="DiameterNet"
            />
            <Line
              type="monotone"
              dataKey="gt"
              stroke="#60a5fa"
              dot={false}
              strokeWidth={1}
              strokeOpacity={0.45}
              isAnimationActive={false}
              name="GT"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
