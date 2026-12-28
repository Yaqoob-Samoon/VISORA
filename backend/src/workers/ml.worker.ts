import { spawn } from "node:child_process";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface } from "node:readline";
import { randomUUID } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { env } from "../config/env.js";

const ROOT = fileURLToPath(
  new URL("../../../", import.meta.url)
);

export interface Prediction {
  rank: number;
  class_id: number;
  class_name: string;
  confidence: number;
}

export interface AnalyzedFrame {
  timestamp_ms: number;
  frame_number: number;
  is_keyframe: boolean;
  embedding: number[];
}

export interface AnalyzedScene {
  scene_number: number;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  frame_agreement: number;
  predictions: Prediction[];
  frames: AnalyzedFrame[];
}

export interface AnalysisResult {
  classifier_version?: string;
  video: string;
  total_scenes: number;
  total_frames_analyzed: number;
  scenes: AnalyzedScene[];
}

export interface WorkerProgress {
  stage: string;
  progress: number;
  current_scene?: number;
  total_scenes?: number;
  prediction?: string;
}

interface WorkerMessage extends Partial<WorkerProgress> {
  type: string;
  id?: string;
  device?: string;
  model?: string;
  epoch?: number;
  loading_seconds?: number;
  processing_seconds?: number;
  message?: string;
  data?: AnalysisResult;
  embedding?: number[];
  dimension?: number;
  encoding_seconds?: number;
}

interface PendingRequest {
  resolve: (message: WorkerMessage) => void;
  reject: (error: Error) => void;
  timer: NodeJS.Timeout;
  onProgress?: (progress: WorkerProgress) => void;
}

export class MLWorker {
  private child: ChildProcessWithoutNullStreams | null = null;

  private ready = false;

  private pending = new Map<string, PendingRequest>();

  private startup: Promise<void> | null = null;

  get isReady(): boolean {
    return this.ready;
  }

  async start(): Promise<void> {
    if (this.ready) return;

    if (this.startup) return this.startup;

    this.startup = this.launch();

    try {
      await this.startup;
    } finally {
      this.startup = null;
    }
  }

  private launch(): Promise<void> {
    return new Promise((resolve, reject) => {
      const python = path.resolve(env.PYTHON_PATH);

      const child = spawn(
        python,
        ["-u", "-m", "ml.inference.worker"],
        {
          cwd: ROOT,
          env: {
            ...process.env,
            PYTHONUNBUFFERED: "1",
            HF_HUB_OFFLINE: "1"
          },
          stdio: ["pipe", "pipe", "pipe"]
        }
      );

      this.child = child;

      const startupTimer = setTimeout(() => {
        fail(new Error("ML worker startup timed out"));
        child.kill("SIGKILL");
      }, 120000);

      const fail = (error: Error) => {
        clearTimeout(startupTimer);

        if (this.child !== child) return;

        this.ready = false;
        this.child = null;

        for (const request of this.pending.values()) {
          clearTimeout(request.timer);
          request.reject(error);
        }

        this.pending.clear();

        reject(error);
      };

      const reader = createInterface({
        input: child.stdout,
        crlfDelay: Infinity
      });

      reader.on("line", (line) => {
        if (this.child !== child) return;

        let message: WorkerMessage;

        try {
          message = JSON.parse(line);
        } catch {
          fail(new Error("Invalid JSON from ML worker"));
          child.kill("SIGKILL");
          return;
        }

        if (message.type === "ready") {
          clearTimeout(startupTimer);

          if (message.model !== "visora_v3_fusion_mlp" || message.epoch !== 20) {
            fail(new Error("V3 Fusion epoch 20 worker required"));
            child.kill("SIGKILL");
            return;
          }
          this.ready = true;

          console.log("[ML] Worker ready");
          console.log("[ML] Device:", message.device);
          console.log("[ML] Model:", message.model);
          console.log("[ML] Epoch:", message.epoch);

          resolve();
          return;
        }

        if (message.type === "fatal") {
          fail(new Error(
            message.message ?? "ML initialization failed"
          ));

          child.kill("SIGKILL");
          return;
        }

        if (!message.id) return;

        const request = this.pending.get(message.id);

        if (!request) return;

        if (message.type === "progress") {
          if (
            typeof message.stage === "string" &&
            typeof message.progress === "number"
          ) {
            request.onProgress?.({
              stage: message.stage,
              progress: message.progress,
              current_scene: message.current_scene,
              total_scenes: message.total_scenes,
              prediction: message.prediction
            });
          }

          return;
        }

        clearTimeout(request.timer);
        this.pending.delete(message.id);

        if (message.type === "error") {
          request.reject(
            new Error(message.message ?? "ML request failed")
          );
        } else {
          request.resolve(message);
        }
      });

      child.stderr.on("data", (data: Buffer) => {
        process.stderr.write(`[Python] ${data.toString()}`);
      });

      child.stdin.on("error", (error) => {
        fail(error);
        child.kill("SIGKILL");
      });

      child.on("error", fail);

      child.on("close", (code) => {
        fail(new Error(`ML worker exited with code ${code}`));
      });
    });
  }

  private async request(
    command: string,
    payload: Record<string, unknown> = {},
    onProgress?: (progress: WorkerProgress) => void,
    timeout = 1800000
  ): Promise<WorkerMessage> {
    await this.start();

    const child = this.child;

    if (!child || !this.ready) {
      throw new Error("ML worker unavailable");
    }

    if (this.pending.size > 0) {
      throw new Error("ML worker is busy");
    }

    const id = randomUUID();

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        this.ready = false;

        child.kill("SIGKILL");

        reject(new Error(`ML ${command} timed out`));
      }, timeout);

      this.pending.set(id, {
        resolve,
        reject,
        timer,
        onProgress
      });

      child.stdin.write(
        JSON.stringify({
          ...payload,
          id,
          command
        }) + "\n"
      );
    });
  }

  async encodeText(query: string): Promise<number[]> {
    const response = await this.request(
      "encode_text",
      { query },
      undefined,
      30000
    );

    const vector = response.embedding;

    if (
      response.type !== "text_embedding" ||
      !Array.isArray(vector) ||
      vector.length !== 512 ||
      !vector.every(Number.isFinite)
    ) {
      throw new Error("Invalid text embedding response");
    }

    const norm = Math.sqrt(
      vector.reduce((sum, value) => sum + value * value, 0)
    );

    if (Math.abs(norm - 1) > 0.001) {
      throw new Error("Text embedding normalization failed");
    }

    return vector;
  }

  async ping(): Promise<boolean> {
    const result = await this.request(
      "ping",
      {},
      undefined,
      10000
    );

    return result.type === "pong";
  }

  async analyze(
    videoPath: string,
    onProgress?: (progress: WorkerProgress) => void
  ): Promise<AnalysisResult> {
    const response = await this.request(
      "analyze",
      {
        video_path: path.resolve(videoPath)
      },
      onProgress
    );

    if (response.type !== "result" || !response.data) {
      throw new Error("Invalid ML analysis response");
    }

    if (response.data.classifier_version !== "3.0.0") {
      throw new Error("Missing V3 prediction identity");
    }
    return response.data;
  }

  async shutdown(): Promise<void> {
    const child = this.child;

    if (!child) return;

    try {
      if (this.ready && this.pending.size === 0) {
        await this.request(
          "shutdown",
          {},
          undefined,
          10000
        );
      } else {
        child.kill("SIGTERM");
      }
    } finally {
      this.ready = false;
      child.stdin.end();

      const timer = setTimeout(() => {
        child.kill("SIGKILL");
      }, 5000);

      timer.unref();

      child.once("close", () => clearTimeout(timer));
    }
  }
}

export const mlWorker = new MLWorker();
