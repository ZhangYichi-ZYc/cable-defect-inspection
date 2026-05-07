import { StatsPayload } from "../api/client";

export default function KpiCards({
  stats,
  fps,
  inferenceMs,
  current,
}: {
  stats: StatsPayload | null;
  fps: number;
  inferenceMs: number;
  current: { meter: number; diameter: number } | null;
}) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
      <Kpi
        label="current meter"
        value={current ? `${current.meter.toFixed(2)} m` : "—"}
      />
      <Kpi
        label="diameter"
        value={
          current ? `${(current.diameter / 1000).toFixed(3)} mm` : "—"
        }
      />
      <Kpi
        label="inference latency"
        value={inferenceMs > 0 ? `${inferenceMs.toFixed(1)} ms` : "—"}
      />
      <Kpi label="frame rate" value={fps > 0 ? `${fps.toFixed(1)} fps` : "—"} />
      <Kpi
        label="frames stored"
        value={stats ? stats.frames.toLocaleString() : "—"}
      />
      <Kpi
        label="defects logged"
        value={stats ? stats.defects.toLocaleString() : "—"}
      />
      <Kpi
        label="bamboo alarms"
        value={stats ? stats.bamboo_alarms.toString() : "—"}
        warn={stats ? stats.bamboo_alarms > 0 : false}
      />
      <Kpi
        label="layout anomalies"
        value={stats ? stats.layout_anomalies.toString() : "—"}
        warn={stats ? stats.layout_anomalies > 0 : false}
      />
    </div>
  );
}

function Kpi({
  label,
  value,
  warn = false,
}: {
  label: string;
  value: string;
  warn?: boolean;
}) {
  return (
    <div className="card flex flex-col items-start">
      <div className="kpi-label">{label}</div>
      <div className={`kpi ${warn ? "text-bad" : ""}`}>{value}</div>
    </div>
  );
}
