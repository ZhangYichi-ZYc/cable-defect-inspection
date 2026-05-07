import axios from "axios";

export type Defect = {
  cls: string;
  bbox: [number, number, number, number];
  severity?: number;
  long_um?: number;
  conf?: number;
  source?: string;
};

export type FramePayload = {
  pulse: number;
  abs_meter: number;
  diameter_um: number;
  diameter_gt_um: number;
  bamboo_alarm: boolean;
  fft_snr_db: number;
  fft_peak_freq_per_m: number;
  fft_peak_period_m: number;
  fft_spectrum: number[];
  fft_freqs: number[];
  cls_probs: number[];
  cls_label: string;
  defects: Defect[];
  ocr_text: string;
  ocr_conf: number;
  layout_anomaly: boolean;
  layout_note: string;
  image_jpeg_b64?: string | null;
  inference_ms: number;
};

export type StatsPayload = {
  frames: number;
  defects: number;
  bamboo_alarms: number;
  prints: number;
  layout_anomalies: number;
  last_meter: number;
  inference_ms_avg: number;
  inference_ms_p95: number;
  fps: number;
};

const baseURL = import.meta.env.VITE_API_BASE || "";

export const api = axios.create({ baseURL });

export function openLiveSocket(onFrame: (f: FramePayload) => void): WebSocket {
  const wsBase =
    (import.meta.env.VITE_WS_BASE as string) ||
    (typeof window !== "undefined"
      ? `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}`
      : "ws://localhost:8000");
  const ws = new WebSocket(`${wsBase}/ws/live`);
  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "frame" && msg.data) onFrame(msg.data as FramePayload);
    } catch (e) {
      // swallow
    }
  };
  return ws;
}

export async function getStats(): Promise<StatsPayload> {
  const r = await api.get<StatsPayload>("/api/stats");
  return r.data;
}

export async function getTrace(start: number, end: number) {
  const r = await api.get("/api/trace", { params: { start, end } });
  return r.data;
}
