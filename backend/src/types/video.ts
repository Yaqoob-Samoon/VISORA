export interface VideoMetadata {
  durationMs: number;
  width: number;
  height: number;
  fps: number;
  codec: string;
  format: string;
  fileSize: number;
  hasAudio: boolean;
}

export interface VideoProbeStream {
  codec_type: string;
  codec_name?: string;
  width?: number;
  height?: number;
  avg_frame_rate?: string;
  r_frame_rate?: string;
  duration?: string;
  disposition?: {
    attached_pic?: number;
  };
}

export interface VideoProbeResult {
  streams: VideoProbeStream[];
  format: {
    duration?: string;
    format_name?: string;
    size?: string;
  };
}
