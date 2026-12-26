import { readFile } from "node:fs/promises";
import path from "node:path";

import { pool } from "./pool.js";
import { env } from "../config/env.js";

const ROOT = path.resolve(
  env.ML_ARTIFACTS_PATH,
  "models/checkpoints/visora_v2"
);

const MODELS = [
  {
    key: "logistic_regression",
    name: "visora-logistic-regression",
    architecture: "LogisticRegression"
  },
  {
    key: "linear_svm",
    name: "visora-linear-svm",
    architecture: "LinearSVM"
  },
  {
    key: "mlp",
    name: "visora-scene-mlp",
    architecture: "SceneMLP"
  }
];

interface Metrics {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  loss: number;
  top5: number;
}

interface EpochRecord {
  epoch: number;
  train: Metrics;
  validation: Metrics;
  seconds: number;
  lr?: number;
}

interface TrainingHistory {
  identity: {
    name: string;
    config: Record<string, unknown>;
    smoke?: boolean;
  };
  history: EpochRecord[];
  best_epoch: number;
  done: boolean;
}

async function readJSON<T>(file: string): Promise<T> {
  return JSON.parse(await readFile(file, "utf8")) as T;
}

function validateMetrics(metrics: Metrics) {
  for (const key of [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "top5"
  ] as const) {
    const value = metrics[key];

    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new Error(`Invalid metric: ${key}`);
    }
  }

  if (!Number.isFinite(metrics.loss) || metrics.loss < 0) {
    throw new Error("Invalid loss");
  }
}

async function main() {
  const comparison = await readJSON<{
    selected: string;
    validation: Record<string, Metrics & { epoch: number }>;
  }>(path.join(ROOT, "comparison.json"));

  const dataset = await readJSON<{
    validation_passed: boolean;
    training_samples: number;
    validation_samples: number;
    testing_samples: number;
    total_classes: number;
  }>(
    path.resolve(
      env.ML_ARTIFACTS_PATH,
      "metrics/independent_validation_final.json"
    )
  );

  if (!dataset.validation_passed || dataset.total_classes !== 365) {
    throw new Error("Invalid dataset validation report");
  }

  if (comparison.selected !== "mlp") {
    throw new Error("Unexpected selected model");
  }

  const client = await pool.connect();

  try {
    await client.query("BEGIN");

    console.log("========================================");
    console.log("VISORA - ML EXPERIMENT IMPORT");
    console.log("========================================");

    const encoder = await client.query(`
      SELECT id
      FROM model_versions
      WHERE name = 'clip-vit-base-patch32'
      AND version = '1.0.0'
    `);

    if (encoder.rowCount !== 1) {
      throw new Error("CLIP encoder missing");
    }

    let totalEpochs = 0;

    for (const model of MODELS) {
      const data = await readJSON<TrainingHistory>(
        path.join(ROOT, model.key, "history.json")
      );

      const metrics = comparison.validation[model.key];

      if (
        !metrics ||
        !data.done ||
        data.identity.smoke ||
        data.identity.name !== model.key ||
        !Array.isArray(data.history) ||
        data.history.length === 0
      ) {
        throw new Error(`Invalid history: ${model.key}`);
      }

      if (metrics.epoch !== data.best_epoch) {
        throw new Error(`Best epoch mismatch: ${model.key}`);
      }

      validateMetrics(metrics);

      for (const [index, epoch] of data.history.entries()) {
        if (epoch.epoch !== index + 1) {
          throw new Error(`Missing epoch: ${model.key}`);
        }

        validateMetrics(epoch.train);
        validateMetrics(epoch.validation);

        if (!Number.isFinite(epoch.seconds) || epoch.seconds < 0) {
          throw new Error("Invalid training duration");
        }
      }

      const best = data.history[data.best_epoch - 1];

      if (!best) {
        throw new Error("Best epoch missing from history");
      }

      for (const key of [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "loss",
        "top5"
      ] as const) {
        if (Math.abs(best.validation[key] - metrics[key]) > 0.000001) {
          throw new Error(`Metric mismatch: ${model.key} ${key}`);
        }
      }

      const duration = data.history.reduce(
        (sum, epoch) => sum + epoch.seconds,
        0
      );

      if (model.key !== "mlp") {
        await client.query(`
          INSERT INTO model_versions (
            name,
            version,
            model_type,
            architecture,
            encoder_id,
            artifact_path,
            configuration,
            is_active
          )
          VALUES (
            $1, '2.0.0', 'classifier',
            $2, $3, $4, $5::jsonb, FALSE
          )
          ON CONFLICT (name, version)
          DO NOTHING
        `, [
          model.name,
          model.architecture,
          encoder.rows[0].id,
          `models/checkpoints/visora_v2/${model.key}/best.pt`,
          JSON.stringify(data.identity.config)
        ]);
      }

      const registry = await client.query(`
        SELECT id, is_active
        FROM model_versions
        WHERE name = $1
        AND version = '2.0.0'
        AND encoder_id = $2
      `, [model.name, encoder.rows[0].id]);

      if (registry.rowCount !== 1) {
        throw new Error(`Model registration missing: ${model.key}`);
      }

      const modelId = registry.rows[0].id;

      await client.query(`
        INSERT INTO experiments (
          model_id,
          experiment_name,
          dataset,
          training_samples,
          validation_samples,
          test_samples,
          epochs,
          best_epoch,
          hyperparameters,
          validation_metrics,
          training_history,
          training_seconds
        )
        VALUES (
          $1, $2, 'Places365',
          $3, $4, $5, $6, $7,
          $8::jsonb, $9::jsonb, $10::jsonb, $11
        )
        ON CONFLICT (model_id, experiment_name)
        DO UPDATE SET
          training_samples = EXCLUDED.training_samples,
          validation_samples = EXCLUDED.validation_samples,
          test_samples = EXCLUDED.test_samples,
          epochs = EXCLUDED.epochs,
          best_epoch = EXCLUDED.best_epoch,
          hyperparameters = EXCLUDED.hyperparameters,
          validation_metrics = EXCLUDED.validation_metrics,
          training_history = EXCLUDED.training_history,
          training_seconds = EXCLUDED.training_seconds
        WHERE experiments.test_metrics IS NULL
      `, [
        modelId,
        `visora_v2_${model.key}`,
        dataset.training_samples,
        dataset.validation_samples,
        dataset.testing_samples,
        data.history.length,
        data.best_epoch,
        JSON.stringify(data.identity.config),
        JSON.stringify(metrics),
        JSON.stringify(data.history),
        duration
      ]);

      totalEpochs += data.history.length;

      console.log(`\nMODEL: ${model.key}`);
      console.log("Total epochs:", data.history.length);
      console.log("Best epoch:", data.best_epoch);
      console.log("Accuracy:", (metrics.accuracy * 100).toFixed(2) + "%");
      console.log("Top 5:", (metrics.top5 * 100).toFixed(2) + "%");
      console.log("Macro F1:", metrics.macro_f1.toFixed(5));
      console.log("Training seconds:", duration.toFixed(2));
    }

    await client.query("COMMIT");

    console.log("\n========================================");
    console.log("Experiments processed:", MODELS.length);
    console.log("Total epochs:", totalEpochs);
    console.log("EXPERIMENT IMPORT COMPLETED");
    console.log("========================================");

  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
}

main()
  .catch(error => {
    console.error("Import failed:", error);
    process.exitCode = 1;
  })
  .finally(async () => {
    await pool.end();
  });
