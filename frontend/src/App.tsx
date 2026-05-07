import { useEffect, useRef, useState } from "react";
import {
  FramePayload,
  StatsPayload,
  getStats,
  openLiveSocket,
} from "./api/client";
import DiameterChart from "./components/DiameterChart";
import FFTSpectrum from "./components/FFTSpectrum";
import DefectFeed from "./components/DefectFeed";
import OcrPanel from "./components/OcrPanel";
import TraceQuery from "./components/TraceQuery";
import KpiCards from "./components/KpiCards";

const NOMINAL_UM = 20_000;
const TOLERANCE_UM = 25;
const HISTORY_LEN = 600;

export default function App() {
  const [frames, setFrames] = useState<FramePayload[]>([]);
  const [stats, setStats] = useState<StatsPayload | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    const ws = openLiveSocket((f) => {
      setFrames((prev) => {
        const next = [...prev, f];
        if (next.length > HISTORY_LEN) next.splice(0, next.length - HISTORY_LEN);
        return next;
      });
    });
    wsRef.current = ws;
    return () => {
      ws.close();
    };
  }, []);

  useEffect(() => {
    const t = setInterval(async () => {
      try {
        const s = await getStats();
        setStats(s);
      } catch {
        // ignore
      }
    }, 1500);
    return () => clearInterval(t);
  }, []);

  const last = frames[frames.length - 1] ?? null;

  const diameterHistory = frames.map((f) => ({
    meter: f.abs_meter,
    pred: f.diameter_um,
    gt: f.diameter_gt_um,
    bamboo: f.bamboo_alarm,
  }));

  return (
    <div className="min-h-screen p-4 max-w-[1500px] mx-auto">
      <header className="mb-4 flex items-baseline justify-between">
        <h1 className="text-xl font-bold">
          Cable High-Speed Inspection
          <span className="text-sm text-slate-400 ml-2">
            DSNT · FFT · MultiTaskNet · CRNN-OCR · Encoder Trace
          </span>
        </h1>
        <div className="text-xs text-slate-500">
          live @ {stats?.fps.toFixed(1) ?? "—"} fps
        </div>
      </header>

      <KpiCards
        stats={stats}
        fps={stats?.fps ?? 0}
        inferenceMs={stats?.inference_ms_avg ?? 0}
        current={
          last
            ? { meter: last.abs_meter, diameter: last.diameter_um }
            : null
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mt-3">
        <DiameterChart
          history={diameterHistory}
          nominalUm={NOMINAL_UM}
          toleranceUm={TOLERANCE_UM}
        />
        <FFTSpectrum
          freqs={last?.fft_freqs ?? []}
          spectrum={last?.fft_spectrum ?? []}
          peakFreq={last?.fft_peak_freq_per_m ?? 0}
          bamboo={last?.bamboo_alarm ?? false}
          snrDb={last?.fft_snr_db ?? 0}
          periodM={last?.fft_peak_period_m ?? 0}
        />
      </div>

      <div className="mt-3">
        <DefectFeed frames={frames} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mt-3">
        <OcrPanel frames={frames} />
        <TraceQuery />
      </div>

      <footer className="text-[10px] text-slate-600 text-center mt-6">
        synthetic data · cpu inference · weights produced by
        <code className="text-slate-500 mx-1">
          python -m cable_system.training.train_all
        </code>
      </footer>
    </div>
  );
}
